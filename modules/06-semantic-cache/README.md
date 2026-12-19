# 06 · Semantic cache for LLM responses

**Question it answers:** *When can a cached LLM answer be served for a prompt
that is similar but not identical, and how do you choose the similarity
threshold so the cache saves money instead of serving wrong answers?*

Most LLM gateway traffic repeats: the same FAQ in different words, the same
"how do I restart a deployment" with different casing. A semantic cache embeds
the prompt, finds the nearest cached prompt, and returns its answer if the
similarity is above a threshold. The catch: *"Convert 10 km to miles"* and
*"Convert 25 km to miles"* are very similar strings with different answers.
Every semantic cache is a classifier, and its false positives are wrong answers
served with full confidence.

This module builds a two-tier cache, evaluates it on a hand-labelled set of
paraphrases and hard near-misses, and turns the measured precision/recall into
a cost model that picks the threshold.

Standard library only. Source: [`semcache.py`](semcache.py), dataset:
[`semcache_dataset.json`](semcache_dataset.json).

## Approach

### Two tiers, one namespace
```
prompt ─► normalise ─► exact tier: dict[(namespace, normalised prompt)]  ──hit──► answer
                  │
                  └──► semantic tier: cosine(embed(prompt), entry) ≥ t
                                       and guards pass               ──hit──► answer
                                                                     ──miss─► LLM, store
```
- **Namespace** = `sha256(model, system prompt, tenant, decoding params)`.
  Two requests can share an entry only if everything besides the user prompt
  matches. Without this, tenant A's answer leaks to tenant B, and a
  `max_tokens=64` answer gets served to a `max_tokens=2048` caller.
- **Sampled responses are not cached** (`temperature > 0`) unless
  `cache_sampled=True`. If the caller asked for diversity, a cache removes it.
- **Normalisation** for the exact tier: NFKC, lowercase, `n't` → `not`,
  punctuation dropped, whitespace collapsed. It is O(1) and can't be wrong.
- LRU eviction with a capacity, an optional TTL, and hit/miss/guard counters.

### The embedder
`HashingEmbedder` is a dependency-free stand-in for a sentence-embedding
model: signed feature hashing (2¹⁸ dims) of content-word unigrams, bigrams
and char 3/4-grams, L2-normalised, so cosine is a dot product. It is hashed
with blake2b, not Python's `hash()`, which is salted per process. A cache
persisted across a restart would otherwise silently stop matching. (A test
checks that vectors match under two `PYTHONHASHSEED`s.) Any
`str -> dict[int, float]` callable can replace it.

It handles word order, casing, punctuation and inflection, plus a small
alias table (`k8s`→`kubernetes`). It does **not** know synonyms. That
limits recall, which the evaluation shows.

### Guards: cheap symbolic checks after the similarity check
A candidate above the threshold is still rejected if:

| guard | rule | catches |
|---|---|---|
| numbers | multiset of numeric literals differs (`5.0` = `5`) | "10 km" vs "25 km", "5 replicas" vs "3 replicas" |
| negation | parity of `not/no/never/without/nor` differs | "pancakes" vs "pancakes without eggs" |
| entity | **both** sides name an entity the other never mentions (Title-case non-initial words, letter+digit names like `A100`) | "capital of France" vs "Germany", "A100" vs "L4" |

On rejection the cache tries the next-best candidate, so "what is 42 km in
miles?" skips the 10 km entry and lands on the 42 km one. The entity guard
needs *both* sides to have an unmatched entity: "restart a deployment on GKE"
adds detail to "restart a deployment" without substituting anything.

### Evaluation
The dataset has 25 intents in 13 "families". Families are hard negatives for
each other (10 km vs 42 km, ibuprofen vs paracetamol, A100 vs H100, by value
vs by key, with vs without eggs). Each intent's canonical prompt is cached,
and its 3 paraphrases are queries that should hit it, 75 in total. There are
also 20 **novel near-misses** with no cached answer that should miss
(Germany, L4, "10 *miles* to km", "Docker *volumes*").

- recall = paraphrases served their own intent's answer / 75
- wrong = paraphrases served a different intent's answer
- novel = near-misses served any answer
- precision = correct / everything served

### When is a hit worth serving? (the economics)
A served hit saves the LLM call `c_llm` if it is right. If it is wrong it
still saves `c_llm`, but costs `c_false`: a support ticket, a retry, a user who
stops trusting the product. Serving is worth it when

```
prec · c_llm > (1 − prec) · (c_false − c_llm)   ⟺   prec > 1 − c_llm / c_false
```

So if a wrong answer costs 10× a model call, the cache needs **> 90%
precision** on the hits it serves. At 100× it needs > 99%. Per request, with
`p_c` and `p_f` the probabilities of a correct and a false hit and `c_lookup`
the embedding+search cost:

```
saving = (p_c + p_f) · c_llm − p_f · c_false − c_lookup
```

`economics` mixes the measured rates into a traffic profile and picks the
saving-maximising threshold for each cost ratio.

## Usage

```bash
python semcache.py sweep        # precision/recall vs threshold, with and without guards
python semcache.py economics    # cost-optimal threshold per c_false/c_llm
python semcache.py simulate     # Zipf traffic through 6 cache configs
python semcache.py query "What is the capital of Germany?" --threshold 0.4
```

Library use:
```python
from semcache import SemanticCache, namespace_key

cache = SemanticCache(threshold=0.8, capacity=50_000, ttl_s=86_400)
ns = namespace_key(
    "llama-3.1-8b-instruct", system_prompt=SYSTEM, tenant="acme", temperature=0, max_tokens=512
)
answer, lookup = cache.get_or_call(prompt, call_llm, ns=ns, temperature=0)
print(lookup.kind, lookup.score, cache.stats.hit_rate)
```

### Guards at work (real output)
```
$ python semcache.py query "What is the capital of Germany?" --threshold 0.4
rejected  0.450  'What is the capital of Australia?'  (guard: entity)
rejected  0.447  'What is the capital of France?'  (guard: entity)
MISS

$ python semcache.py query "How much memory does an NVIDIA L4 have?" --threshold 0.4
rejected  0.741  'How much memory does an NVIDIA A100 have?'  (guard: entity)
rejected  0.741  'How much memory does an NVIDIA H100 have?'  (guard: entity)
MISS
$ python semcache.py query "How much memory does an NVIDIA L4 have?" --threshold 0.4 --no-guards
SEMANTIC 0.741  'How much memory does an NVIDIA A100 have?' -> gpu-a100-memory

$ python semcache.py query "Convert 25 km to miles" --threshold 0.6
rejected  0.673  'Convert 10 km to miles'  (guard: numbers)
rejected  0.673  'Convert 42 km to miles'  (guard: numbers)
MISS

$ python semcache.py query "Convert 10 miles to km" --threshold 0.6
SEMANTIC 0.911  'Convert 10 km to miles' -> km-to-miles          ← wrong, and no guard catches it

$ python semcache.py query "Give me a simple recipe for pancakes without milk" --threshold 0.4
SEMANTIC 0.785  'Give me a simple recipe for pancakes without eggs' -> recipe-pancakes-no-eggs   ← also wrong
```

### Threshold sweep
```
$ python semcache.py sweep
dataset: 75 answerable paraphrases, 20 novel near-misses

                      ---- no guards ----        ---- with guards ----
threshold   recall  wrong  novel  prec.    recall  wrong  novel  prec.
     0.30    97.3%      1     19  78.5%     96.0%      1     14  82.8%
     0.40    88.0%      1     18  77.6%     88.0%      1     13  82.5%
     0.50    72.0%      0     14  79.4%     72.0%      0     10  84.4%
     0.55    68.0%      0     13  79.7%     68.0%      0      9  85.0%
     0.60    60.0%      0     13  77.6%     60.0%      0      9  83.3%
     0.65    54.7%      0     10  80.4%     54.7%      0      6  87.2%
     0.70    49.3%      0      6  86.0%     49.3%      0      4  90.2%
     0.75    34.7%      0      4  86.7%     34.7%      0      4  86.7%
     0.80    26.7%      0      1  95.2%     26.7%      0      1  95.2%
     0.85    18.7%      0      1  93.3%     18.7%      0      1  93.3%
     0.90    10.7%      0      1  88.9%     10.7%      0      1  88.9%
     0.95     5.3%      0      0  100.0%      5.3%      0      0  100.0%

normalised exact match:   0.0%      0      0  100.0%
```

### Cost-optimal threshold
```
$ python semcache.py economics
traffic mix: 30% repeats of a cached intent, 10% near-misses, rest unrelated
lookup cost 1% of an LLM call; saving as % of no-cache spend

c_false/c_llm  needs prec.  best threshold  guards   prec.  hit/req  false/req   saving
            0         0.0%            0.30      no   74.7%    39.1%      9.90%    38.1%
            1         0.0%            0.30      no   74.7%    39.1%      9.90%    28.2%
            3        66.7%            0.30     yes   79.6%    36.2%      7.40%    13.0%
           10        90.0%            0.80     yes   94.1%     8.5%      0.50%     2.5%
           30        96.7%            0.95     yes  100.0%     1.6%      0.00%     0.6%
          100        99.0%            0.95     yes  100.0%     1.6%      0.00%     0.6%
```
The traffic mix is an assumption (flags `--repeat-share`, `--near-miss-share`,
`--lookup-cost`). The precision/recall behind it is measured.

### Traffic simulation
```
$ python semcache.py simulate
5,000 requests, Zipf(s=1.0) over intents, cold start

config                             hit rate   exact  semantic  false hits
raw exact (string == string)          84.2%   84.2%      0.0%      0 (0.00%)
normalised exact                      97.6%   97.6%      0.0%      0 (0.00%)
semantic t=0.6, no guards             98.8%   61.3%     37.5%    602 (12.04%)
semantic t=0.6, guards                98.7%   63.9%     34.8%    397 (7.94%)
semantic t=0.8, no guards             98.1%   85.1%     13.0%     10 (0.20%)
semantic t=0.8, guards                98.1%   85.1%     13.0%     10 (0.20%)
```
All 45 intents (25 cached groups + 20 near-miss prompts) are drawn by Zipf
popularity. Each request is a random variant with user noise (casing,
trailing `?`, double spaces). Every miss is answered and stored.

## Takeaways
- **Normalise before you embed.** Lowercase + punctuation + whitespace took
  the exact-tier hit rate from 84.2% to 97.6% with zero false hits. In the
  simulation, the semantic tier at t=0.8 added only **+0.5 pp** of hits on top
  of that (98.1% total) and introduced 10 wrong answers. Its 13% "semantic"
  share is mostly traffic exact match would have caught anyway once the
  paraphrase was stored. Measure the **marginal** hit rate over normalised
  exact match, not the semantic tier's own hit rate.
- **The threshold is a business decision, not a tuning knob.** The break-even
  is `precision > 1 − c_llm/c_false`. With cheap mistakes (c_false ≈ c_llm, e.g.
  autocomplete) a loose t=0.3 saves 28% of spend while serving a wrong answer
  on ~10% of requests. With a 10× mistake cost the best threshold is 0.8 and
  the saving falls to 2.5%. At 30× and above, almost nothing is worth serving
  semantically. For support bots, medical or financial answers, a semantic
  cache is mostly a liability. Exact caching plus provider prompt caching is
  the safer play.
- **Near-misses, not paraphrases, set the threshold.** "Convert 10 miles to
  km" scores **0.911** against "Convert 10 km to miles", higher than 71 of the
  75 true paraphrases. Its features are order-insensitive, so the reversed
  direction looks like a match. One typo ("deploymnet") drops a true paraphrase
  to 0.655. On this lexical embedder the score distributions overlap, and no
  single threshold separates them.
- **Guards buy precision almost for free.** At t=0.65 they cut near-miss hits
  from 10 to 6 with no recall loss. At t=0.3 they cut them from 19 to 14 for
  1.3 pp of recall (the negation guard rejecting "revert the commit *without*
  losing changes"). They don't help at high thresholds, where the remaining
  errors are semantic (direction, "without milk" vs "without eggs"), not
  symbolic.
- **Re-weighting the features didn't fix it.** A small grid over char-n-gram
  and bigram weights (0.5–3×, bigrams on/off) moved recall at t=0.8 between
  27% and 39% and false hits between 1 and 4. That is a move along the same
  frontier, not a better one. Moving the frontier needs a better embedding
  model, or a re-ranker / LLM judge on the top candidate.
- **The namespace key is a correctness feature.** Model, system prompt,
  tenant and decoding parameters all change the answer. A cache keyed on the
  prompt alone is a cross-tenant data leak.
- **Semantic caching ≠ prefix (KV) caching.** vLLM's automatic prefix caching
  and provider prompt caching reuse the KV cache of an identical prompt
  *prefix*. They save prefill compute, but the answer is still generated, so
  they are always correct. A semantic cache skips generation entirely, so it
  can be wrong.

## Limitations
- The embedder is lexical. A sentence-embedding model would raise recall on
  real paraphrases ("eggless" ≈ "without eggs"), but it brings its own
  near-miss failures, and the threshold would have to be re-derived. The
  sweep/economics harness works with any embedder; the numbers above are only
  for this one.
- 95 hand-labelled prompts is small and written by one person. Treat the
  curves as an illustration of the method, not as a threshold to copy. Build
  the labelled set from your own traffic logs.
- Brute-force search is O(cached entries) per lookup in the namespace. Past
  ~10⁵ entries this needs an ANN index (see module 29, vector-index-bench),
  which adds its own recall loss.
- Guards are English-only heuristics. The entity guard fails open on
  all-lowercase input ("capital of germany") and doesn't catch common-noun
  substitutions ("volumes" vs "images") or direction swaps.
- In-process, single-node. A production cache would live in Redis or a vector
  store, be keyed by namespace, and be invalidated when the model, system
  prompt or underlying data changes. TTL is the blunt version of that.
- The simulation's 45-intent universe saturates quickly. Absolute hit rates
  depend on how much your traffic repeats. The comparison between tiers is the
  useful part.

## Next
- Plug in a real embedding model (optional dependency) and re-run the sweep
  side by side.
- Add a re-rank step (cross-encoder or small-LLM judge) on the top candidate
  and measure its precision gain against its added latency.
