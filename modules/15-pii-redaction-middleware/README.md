# 15 · PII redaction middleware

**Question it answers:** *Our LLM gateway forwards prompts to a vendor and writes
prompts and completions to logs and traces. How do we keep PII out of both
without breaking the product, given that completions arrive as a stream of
tiny deltas?*

Every request reaches three sinks, and each needs a different view of the same text:

| sink | what it should see | action here |
|------|--------------------|-------------|
| model vendor | enough to answer, no raw identifiers | request-scoped placeholders `[EMAIL_1]`, restored on the way back |
| logs / traces | joinable but not reversible | keyed HMAC `<EMAIL:9b5feaac192b>` |
| the user | their own data, intact | placeholders rehydrated in the response stream |

Two problems are easy to get wrong and easy to measure. On the workloads below:
- **Per-delta redaction leaks every entity.** Model output streams as 1–6 character
  deltas. A card number never arrives in one delta, so a regex applied to each
  delta never matches it. In the test, 3,684 of 3,684 entities leaked. Coalescing
  deltas to 8–32 characters still leaked 69.2%.
- **Unvalidated regexes flood you with false positives.** A 16-digit order ID looks
  like a card, and a 12-digit invoice number looks like an Aadhaar. Plain regexes flagged
  100% of all ten ID- and version-shaped hard-negative categories. Checksums cut order IDs to 9.8%, close to the 1 in 10 that
  Luhn passes by chance, and removed all SKU, never-issued-SSN and bad-octet
  false positives.

Source: [`piiredact.py`](piiredact.py). Tests: [`test_piiredact.py`](test_piiredact.py).
Standard library only.

> **Build vs reuse.** For named-entity PII (names, addresses), use an NER-based
> analyzer such as [Microsoft Presidio](https://github.com/microsoft/presidio).
> Regexes cannot find "Priya" or "12 MG Road". This module covers the gateway
> mechanics around any detector: validation, overlap resolution, per-sink actions,
> reversible placeholders, and correct streaming. A Presidio analyzer can sit behind
> the same `Transform` interface.

## Approach

### Validated detectors
Each detector is a **bounded** regex plus a structural check:

| kind | shape | validator |
|------|-------|-----------|
| `CREDIT_CARD` | 13–19 digits, optional single space/dash separators | Luhn, not all one digit |
| `AADHAAR` | 12 digits, `4-4-4` or contiguous, first digit 2–9 | Verhoeff (UIDAI's check digit) |
| `PAN` | `AAAAA9999A` | 4th char is an entity code (`P C H F A T B L J G`) |
| `IBAN` | 2 letters, 2 check digits, BBAN, optional groups of 4 | ISO 13616 mod-97 = 1, length 15–34 |
| `US_SSN` | `AAA-GG-SSSS` | area not 000/666/9xx, group not 00, serial not 0000 |
| `PHONE` | Indian mobile (`+91`/`0` prefix, starts 6–9), NANP, other E.164 | NANP: area and exchange start 2–9 |
| `IP_ADDRESS` | dotted quad | octets ≤ 255, no leading zeros |
| `EMAIL` | local@domain, labels and TLD bounded | none |
| `SECRET` | `AKIA`/`ASIA` + 16, `ghp_` + 36, `sk-`/`sk-proj-` keys | none |

Validators make different trade-offs. Luhn misses `09↔90` transpositions. Verhoeff
catches every single-digit error and every adjacent transposition, and the tests
check both properties. Neither check helps with random numbers that happen to
validate: about 1 in 10 random digit strings pass Luhn or Verhoeff.

Candidates are found at **every start position**: the pattern is wrapped as
`(?=(?P<m>...))`. Overlaps are resolved greedily, leftmost start first and longest
match second. An IBAN therefore wins over the card-shaped digits inside it. The
Aadhaar pattern refuses to begin or end inside a longer run of digit groups, so the
first 12 digits of a `4-4-4-4` card are not read as an Aadhaar.

### Actions per sink
- `placeholder`: `[KIND_n]`. Numbered per request in order of first appearance, and
  values are normalised first, so `4111 1111 1111 1111` and `4111111111111111` share
  one token. The `Vault` lives only for the request and is never logged.
- `hash`: `HMAC-SHA256(key, kind:normalised)[:12]`. Logs can still be joined ("same
  card in 40 requests") without being reversible. **A key is mandatory.** An unkeyed
  hash of a phone number is not anonymisation, because the space of Indian mobile
  numbers is small enough to enumerate.
- `mask` (`[KIND]`) and `allow` complete the policy. Policies apply per kind, so
  you can allow IPs to the vendor while hashing them in logs.

### Streaming: the output must equal batch redaction of the full text
`StreamTransformer` wraps any `Transform` (the redactor or the rehydrator). It
guarantees `stream(chunks) == batch("".join(chunks))` for **every** chunking. On
each delta it emits text only up to a *safe cut*, a point where every span starting
earlier is already decided:

- **fixed cut** = `n − (max_len + lookahead)`. Every pattern is bounded, so a match
  that starts before this point ends, lookahead included, inside the buffer. The
  longest pattern (email, 146 chars) sets the holdback for all text.
- **run cut**: for each detector, find where the longest buffer suffix made only of
  characters the detector can consume begins (`[\d -]` for cards,
  `[A-Za-z0-9._%+@-]` for email, and so on). A match that starts earlier must stop at
  the non-consumable character just before that suffix. The run cut is the minimum
  over detectors.

The maximum of two safe cuts is still safe, so `mode="run"` emits up to
`max(fixed, run)`. In practice that holds back only the current word or digit group.
If a chosen span straddles the cut, it is already complete, so the cut moves to the
span's end. Eight characters of raw left context are kept for lookbehinds. The tests
check the two assumptions this rests on against the compiled regexes:
`sre_parse(...).getwidth()` must be within `max_len`, and every fuzzed match must
consist only of run-class characters.

Placeholders get the same treatment in the other direction. When the vendor streams
`[IB|AN|_1|]`, rehydrating each delta on its own can never restore it.

## Usage

```bash
uv run python modules/15-pii-redaction-middleware/piiredact.py demo
uv run python modules/15-pii-redaction-middleware/piiredact.py eval   [--docs 3000]
uv run python modules/15-pii-redaction-middleware/piiredact.py stream [--replies 2000]
PII_HMAC_KEY=... uv run python modules/15-pii-redaction-middleware/piiredact.py redact --action hash < app.log
```

`redact` streams stdin to stdout in 4 KiB blocks with bounded memory, which makes
it usable as a log filter.

### `demo`: one request through all three sinks (real output)

```text
user prompt:
  Hi, I'm Priya. My card 4111 1111 1111 1111 was charged twice. Refund to IBAN GB82 WEST 1234 5698 7654 32 and mail priya.sharma@example.com, or call +91 98765 43210. Order #4024007198643712 (not a card).

to vendor (placeholders, vault stays in the gateway):
  Hi, I'm Priya. My card [CREDIT_CARD_1] was charged twice. Refund to IBAN [IBAN_1] and mail [EMAIL_1], or call [PHONE_1]. Order #4024007198643712 (not a card).

to logs (keyed HMAC, joinable across requests, not reversible):
  Hi, I'm Priya. My card <CREDIT_CARD:894c40e9fcd1> was charged twice. Refund to IBAN <IBAN:32ce39002acb> and mail <EMAIL:9b5feaac192b>, or call <PHONE:c80447747530>. Order #4024007198643712 (not a card).

vendor streams (|-separated deltas):
  I've| op|ened |a |re|fu|nd t|o |[IB|AN|_1|] for| the |du|pli|ca|te ch|ar|ge| on| [|CREDI|T_|CAR|D_|1].| A c|onfir|mat|io|n go|es |to| [E|MAIL|_1|].

user sees, naive per-delta rehydration:
  I've opened a refund to [IBAN_1] for the duplicate charge on [CREDIT_CARD_1]. A confirmation goes to [EMAIL_1].

user sees, StreamTransformer:
  I've opened a refund to GB82 WEST 1234 5698 7654 32 for the duplicate charge on 4111 1111 1111 1111. A confirmation goes to priya.sharma@example.com.

log path, model echoes the card across deltas: Your card 4111| 1111 11|11 1111 is| now blocked.
  naive per-delta mask: Your card 4111 1111 1111 1111 is now blocked.
  StreamTransformer:    Your card [CREDIT_CARD] is now blocked.
```

### `eval`: plain regex vs validated detectors (real output)
The labelled synthetic corpus mixes supported PII shapes, hard negatives, and 4% of
PII written in shapes the detectors do not cover (counted separately, not hidden).

```text
corpus: 3000 docs, 4567 PII entities, 4501 hard negatives (seed 15)

per kind            naive regex          validated
                    prec    rec   FP     prec    rec   FP
  EMAIL            100.0% 100.0%    0   100.0% 100.0%    0
  CREDIT_CARD       29.4% 100.0% 1149    78.8% 100.0%  129
  AADHAAR           57.8% 100.0%  358    92.5% 100.0%   40
  PAN               59.0% 100.0%  365   100.0% 100.0%    0
  IBAN              55.9% 100.0%  369   100.0% 100.0%    0
  US_SSN            57.0% 100.0%  385   100.0% 100.0%    0
  PHONE             58.0% 100.0%  356    58.0% 100.0%  356
  IP_ADDRESS        37.8% 100.0%  737    55.3% 100.0%  362
  SECRET           100.0% 100.0%    0   100.0% 100.0%    0
  ALL               54.1% 100.0% 3719    83.2% 100.0%  887
  unsupported shapes (spelled-out email, card split by a newline): 0/186 caught

hard negatives flagged as PII   naive   validated
  order id (16 digits)          100.0%      9.8%   (n=408)
  invoice no (12 digits)        100.0%     11.2%   (n=358)
  epoch ms timestamp            100.0%      7.8%   (n=386)
  ISBN-13                       100.0%      9.3%   (n=354)
  SKU shaped like PAN           100.0%      0.0%   (n=365)
  IBAN, bad check digits        100.0%      7.0%   (n=369)
  SSN-shaped, never issued      100.0%      0.0%   (n=386)
  version, octet > 255          100.0%      0.0%   (n=375)
  version, valid octets         100.0%    100.0%   (n=362)
  courier AWB (10 digits)       100.0%    100.0%   (n=356)
  UUID / git SHA                  0.3%      0.0%   (n=399)
  date / amount                   0.0%      0.0%   (n=383)
```

### `stream`: per-delta vs StreamTransformer on model replies (real output)
Replies echo PII back, as a support bot does. Deltas are 1–6 characters, which is
roughly what token-by-token SSE produces: BPE tokenizers split numbers into 1–3
digit pieces.

```text
2000 replies, 3684 PII entities, 81379 deltas of 1-6 chars

leaks to the log sink (entity has >=1 raw char emitted):
  batch redaction of the full text      0
  naive per-delta redaction          3684  (100.0% of entities, 92.6% of replies)
  naive, coalesced 8-32 char deltas  2551  (69.2% of entities)
  StreamTransformer mode=run        output != batch in 0 replies
  StreamTransformer mode=fixed      output != batch in 0 replies

holdback cost (delay in deltas between a char arriving and leaving):
  mode=run    p50   1  p90   4  p99  12  max  22  chars delayed  67.5%  max buffered 57
  mode=fixed  p50  20  p90  40  p99  47  max  54  chars delayed  98.1%  max buffered 148

vendor round trip (placeholders restored for the user):
  placeholders 3684, left broken by naive per-delta rehydration 3684 (100.0%), stream mismatches 0
```

The delay is counted in deltas. Multiply by your TPOT to get wall-clock time.

## Takeaways
- **Redact the stream, not the deltas.** Per-delta redaction is the default in most
  logging middleware, and it is exactly wrong for LLM output: an entity almost never
  arrives in one delta. Larger deltas do not fix it either (69.2% still leaked).
  Correctness needs state across deltas and a proof of how much to hold back.
- **Choose the holdback by proof, not by guess.** A fixed holdback sized to the longest
  pattern is correct but delays almost every character (p50 of 20 deltas). The
  run-class cut is just as correct, verified on every chunking in the tests, and
  delays the median character by one delta.
- **A checksum is cheap precision.** Luhn, Verhoeff and mod-97 took overall precision
  from 54.1% to 83.2% at no recall cost on this corpus. What remains is structural:
  a 10-digit courier number *is* a valid Indian mobile number. Fix it with context
  or allow-lists, not with more regex.
- **Different sinks need different actions.** Vendors get reversible, request-scoped
  placeholders so the product keeps working. Logs get keyed hashes so you can still
  debug "the same card failing 40 times" without storing it.

## Limitations
- Pattern-based only: no names, addresses or free-text identifiers, and spelled-out
  or line-broken PII is missed (0/186 above). Pair it with an NER analyzer such as
  Presidio for those.
- The corpus is synthetic, so recall on supported shapes is 100% by construction. The
  precision numbers on hard negatives are the part that transfers. Real traffic will
  contain formats not covered here (other countries' IDs, IBANs from other
  countries with their own BBAN rules).
- Structural false positives remain: valid-octet version strings read as IPs,
  10-digit tracking numbers read as phones, and about 10% of random 12–19 digit IDs
  pass a checksum.
- Placeholders show the vendor the *type* of each value, and a user who types a
  literal `[EMAIL_1]` gets their own email substituted back. That is harmless
  because the vault is per request, but worth knowing.
- Text only: no tool-call arguments in JSON, images, or file attachments.

## Next
- A JSON-aware mode for tool-call arguments and `response_format` outputs, where a
  redaction must not break the JSON.
- A Presidio analyzer adapter behind `Transform`, with the same stream == batch
  property tests.
- An OTel Collector `transform`/`redaction` processor config that applies the same
  policy to `gen_ai.input.messages` (module 14), validated in CI.
