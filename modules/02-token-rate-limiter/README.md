# 02 · Token-aware, per-tenant rate limiter

**Question it answers:** *How do you rate-limit an LLM gateway by tokens per
minute, per tenant, without letting one noisy tenant starve everyone else?*

Requests-per-second limits don't work well for LLMs. One request can cost 50
tokens or 50,000, and GPU time scales with tokens. So a gateway needs limits on
**tokens per minute (TPM)** as well as requests per minute (RPM). That raises
two problems that a classic HTTP rate limiter never has to deal with:

1. **The cost isn't known at admission.** Output length is only known once the
   stream finishes.
2. **Shared capacity has to be divided fairly.** A batch job and an interactive
   chat tenant draw on the same GPU pool.

## Approach

### Token bucket with debt
Each limit is a token bucket. It refills at `r = TPM / 60` tokens/s up to a burst
`C = r × burst_seconds`:

```
balance(t)   = min(C, balance(t0) + r·(t − t0))
retry_after  = (n − balance) / r        if n ≤ C
             = ∞                        if n > C   (never admittable: return 4xx, not 429)
```

### Reserve → settle
At admission the limiter charges the worst case, `prompt_tokens + max_tokens`,
against three buckets: tenant RPM, tenant TPM and global TPM. It checks all
three **before** charging any of them, so a rejection never leaves a partial
charge behind. When the response completes, `settle(id, actual_tokens)` makes up
the difference:

- **actual < reserved:** refund, capped at `C`.
- **actual > reserved:** debit. The balance can go **negative**, and the tenant
  has to pay that debt back before its next admission. This happens when a
  backend ignores `max_tokens` or the tokenizer estimate was low. Allowing debt
  keeps the long-run rate correct even when individual estimates are wrong.

### Weighted max-min fair share (water-filling)
Per-tenant TPM is recomputed every second from an EWMA of each tenant's
*offered* demand `dᵢ` and weight `wᵢ`:

```
repeat:
  level = remaining_capacity / Σ wᵢ  (over unsatisfied tenants)
  every tenant with dᵢ − allocᵢ ≤ level·wᵢ gets its full demand and drops out
until nobody drops out → everyone left gets level·wᵢ
leftover (under-load) is spread by weight → work-conserving, idle tenants can burst
```

Demand is measured on offered traffic, rejected requests included. If it were
measured on admitted traffic, a throttled tenant's measured demand would shrink
and it would never earn its share back.

## Usage

Split a 600k TPM budget across tenants (`name=demand[:weight]`):

```bash
python ratelimit.py --global-tpm 600000 \
  --fair-share batch=2400000 chat-a=120000 chat-b=90000 premium=600000:3
```
```
batch        demand    2,400,000  w=1    ->      102,000 TPM
chat-a       demand      120,000  w=1    ->      102,000 TPM
chat-b       demand       90,000  w=1    ->       90,000 TPM
premium      demand      600,000  w=3    ->      306,000 TPM
```

chat-b asks for less than its share and gets all of it. The remaining 510k TPM
is split 1:1:3 among the tenants that are still unsatisfied.

### Noisy-neighbour simulation
A batch job offers 40k reserved tok/s (20 req/s × 2,000 tokens) against a 10k
tok/s budget, next to two small chat tenants. Arrivals are Poisson and arrive
in random order within each 1 s tick. Requests use fewer tokens than they
reserve, so refunds apply.

```bash
python ratelimit.py --simulate
```
```
global budget 600,000 TPM (10,000 tok/s), 300s simulated, seed=7

policy=global
  tenant     demand tok/s fair share  success used tok/s
  batch-job        40,000      6,500    22.4%      8,082
  chat-a            2,000      2,000    80.6%      1,309
  chat-b            1,500      1,500    51.1%        770
  Jain fairness (admitted reservation / fair share): 0.936

policy=fair
  tenant     demand tok/s fair share  success used tok/s
  batch-job        40,000      6,500    18.1%      6,546
  chat-a            2,000      2,000    98.1%      1,592
  chat-b            1,500      1,500    84.8%      1,279
  Jain fairness (admitted reservation / fair share): 0.995
```

The Jain index is computed over `min(1, admitted_reserved_tokens / fair_share)`
per tenant, where 1.0 means every tenant got its max-min share.

## Takeaways
- **A shared bucket penalizes large requests.** Under the global-only policy,
  chat-b (1,500-token requests) gets 51% success while chat-a (1,000-token
  requests) gets 81%. Both stay well inside their fair share. Small requests fit
  into the bucket as soon as it partly refills, while large ones keep losing the
  race. Per-tenant buckets remove that contention.
- **Fair share at the mean isn't 100%.** chat-b's share equals its *mean*
  demand, yet it only reaches 85% success. Poisson bursts go above the mean and
  the EWMA lags behind. If you want an SLO on admission rate, provision
  `share ≥ mean + headroom`, or give interactive tenants a higher weight.
- **Isolation costs some utilization.** Total used throughput drops from about
  10.2k to about 9.4k tok/s under the fair policy, because share reserved for
  chat tenants sometimes goes unused within a tick. The shares are recomputed
  every second, which keeps that loss small. Static per-tenant quotas would
  waste far more.
- **Reserving `max_tokens` is conservative.** Clients that send
  `max_tokens=32k` by default use up their own quota. Expose the
  reserve-vs-actual gap in metrics so teams set realistic limits.
- **Separate "retry later" from "never".** A request bigger than the burst
  returns `retry_after = ∞` (`*_exceeds_burst`). Mapping that to a 429 would
  send clients into an endless retry loop.

## Limitations
- Single process, in memory. A multi-replica gateway needs shared state, e.g. a
  Redis Lua script that runs the check-then-charge atomically, or GCRA (the
  same maths stored as a single timestamp per key).
- Prompt tokens are taken as given. A real gateway must tokenize, or estimate
  from character count, using the model's tokenizer.
- The simulation is a 1 s tick model, not a full request-lifecycle model.
  Requests settle instantly, so it ignores in-flight reservations held for the
  length of a long generation.
- Max-min fairness works on token volume, not GPU cost. Prefill and decode
  tokens are priced the same, and they aren't on real hardware.

## Next
- Redis-backed variant with a Lua script and a multi-replica concurrency test.
- Separate prompt and completion weights (e.g. count decode tokens × k).
