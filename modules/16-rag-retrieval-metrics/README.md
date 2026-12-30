# 16 · RAG retrieval metrics

**Question it answers:** *We swapped the embedding model in our RAG pipeline and
nDCG@10 went up by two points. Is the new retriever actually better, or did the
evaluation flatter it?*

Computing recall@k, MRR and nDCG takes a few lines of code. The numbers move a
lot more because of evaluation choices nobody writes down. On the seeded 500-query benchmark below:

| trap | what it did to the number |
|------|---------------------------|
| ideal DCG computed from the retrieved list instead of the qrels | nDCG@10 0.4395 → **0.5679** (+29%), 60.6% of queries inflated |
| chunks scored as if they were documents | recall@10 0.4405 → **0.7954**; 145/500 queries reported recall **> 1** |
| judged queries missing from the run dropped (trec_eval default) | B − A = **+0.0197** when skipped, **−0.0078** when counted as 0 |
| exact score ties from RRF hybrid fusion | 498/500 queries tied; per-query nDCG@10 can swing by up to 0.3691 |
| 50-query golden set | a real +0.022 nDCG gain measured as **−0.024** (p = 0.49) |

Source: [`rageval.py`](rageval.py). Tests: [`test_rageval.py`](test_rageval.py).
The library is standard library only. The dev group adds `pytrec-eval-terrier` so CI can check
results against the real trec_eval.

> **Build vs reuse.** For offline IR evaluation, use
> [trec_eval](https://github.com/usnistgov/trec_eval) through
> [pytrec_eval](https://github.com/cvangysel/pytrec_eval) or
> [ir-measures](https://github.com/terrierteam/ir_measures). This module is
> **parity-tested against trec_eval**. Its value is in the parts those tools leave to
> you: chunk→document collapsing, choosing a missing-query policy, tie-aware
> expectations, a paired significance test, and an eval that runs in-process
> with no C extension.

## Approach

### Inputs and ranking
Inputs are standard TREC files. Qrels lines are `qid iter docid grade`, and run lines are
`qid Q0 docid rank score tag`. Ranking follows trec_eval exactly:

- Documents are sorted by **score**, so the rank column is ignored. If you reorder
  results after scoring (a reranker, business rules), you must rewrite the scores too.
- **Ties are broken by docid descending.** (This was checked empirically against trec_eval:
  with `a` and `b` tied, `b` is ranked first.)
- Unjudged documents count as non-relevant. `eval` prints **judged@10 coverage**
  so you can see how much of the top 10 was ever judged.

### Metrics
Every metric is a function of `rels`, the grade at each rank (duplicates allowed),
and `all_rels`, the grades of every judged document for the query. Only grades of
at least `level` count as relevant.

| metric | definition | note |
|--------|------------|------|
| `P_k` | relevant in top k / **k** | divides by k even when fewer than k results came back |
| `recall_k` | relevant in top k / all relevant in qrels | |
| `success_k` | 1 if any relevant doc is in the top k | "did the generator see at least one relevant chunk" |
| `recip_rank` | 1 / rank of first relevant | MRR is its mean |
| `map`, `map_cut_k` | Σ P@rank over relevant ranks / **all** relevant | |
| `Rprec` | P@R, with R = number of relevant docs | |
| `ndcg_cut_k`, `ndcg` | DCG / IDCG, gain = grade, discount 1/log2(rank+1) | IDCG from **all judged docs**. nDCG ignores `level` |

`gain="exp"` gives the Burges gain, 2^grade − 1. trec_eval uses linear gain, which is the default here.

Parity: [`test_rageval.py`](test_rageval.py) holds golden values produced by trec_eval
and, in CI, compares all nine metrics on randomized runs that include ties, graded
judgments, missing queries and orphan queries. On the 500-query demo files the
largest difference was **2.2e-16** across 3 runs × 9 metrics, including the tie-heavy RRF run.

### Query-set policy
| query is… | trec_eval default | `trec_eval -c` | here |
|-----------|-------------------|----------------|------|
| in qrels and in the run | scored | scored | scored |
| in qrels, missing from run | **dropped** | scored 0 | `missing="skip"` / `"zero"`; the CLI defaults to `zero` |
| judged but with no relevant docs | scored (all 0) | scored (all 0) | scored, and listed in a warning |
| in run, not in qrels | ignored | ignored | ignored, and listed in a warning |

A retriever that times out writes no lines for that query. Under the default
policy those failures disappear from the mean.

### Chunks and hybrid search
- `collapse_chunks` maps chunk ids to document ids (by default the id before `#`) and keeps each document's max chunk score.
  `naive_chunk_grades` reproduces the common mistake of labelling each chunk with its
  document's grade, which keeps duplicates.
- `rrf` implements reciprocal-rank fusion (Cormack, Clarke & Büttcher, 2009):
  `score(d) = Σ_i 1 / (60 + rank_i(d))`. A document found only at rank r of one
  list gets **exactly** the same float as a document found only at rank r of the other list.
  Fused rankings are therefore full of ties.

### Tie-aware metrics
For a tie group of n documents with r relevant, starting at position s, and with
every order of the group equally likely:

- **P@k, recall@k:** E[hits] = Σ_groups r · |group ∩ [1, k]| / n (linearity of expectation).
- **nDCG@k:** E[DCG] = Σ_groups mean_gain · Σ_{p ∈ group, p ≤ k} 1/log2(p+1).
- **RR:** P(first relevant at offset j) = C(n−1−j, r−1) / C(n, r), so
  E[RR] = Σ_j P(j) / (s + j). Earlier groups contain no relevant document, so this is exact.
- **success@k:** 1 − C(n−r, m) / C(n, m), where m is the number of the group's slots inside the cutoff.
- **Bounds** (all metrics, including AP): relevant docs sorted first or last within each group.

Tests check the closed forms against brute-force enumeration of every permutation
(40 random cases × 6 metrics, plus the bounds for MAP).

### Is B better than A?
Per-query deltas d_q = B_q − A_q are computed on **the same queries**:
- a percentile bootstrap 95% CI of mean(d) (10,000 resamples);
- a two-sided paired randomization test: flip the sign of each d_q at random, with
  p = (#{|mean| ≥ |observed|} + 1) / (N + 1);
- win/tie/loss counts.

Retrieval scores vary far more between queries than between systems, and pairing
cancels that variance. `unpaired_ci` shows the CI you would get if you ignored the pairing.

## Usage

```bash
uv run python modules/16-rag-retrieval-metrics/rageval.py demo --write-dir /tmp/rag16
```

Synthetic benchmark (seed 7): 500 queries, 1–6 relevant docs per query graded 1–3, 150
distractors, and 1–4 chunks per document. Doc ids are random hex. A system's score is
`difficulty_q · signal · grade + shared doc noise + system noise`, and each system returns its top 20 chunks.
System A has signal 1.0, B has 1.05 (slightly better embeddings) and L (lexical) has 0.9.
Per-query difficulty and doc noise are shared across systems, as with real retrievers.
These are simulated systems. The point is how much each evaluation choice moves the numbers, not the absolute values.

```
synthetic bench: 500 queries, 3.39 relevant docs/query
each system returns its top-20 chunks

[1] doc-level metrics (chunks collapsed to documents, missing queries = 0)
system  ndcg_cut_10  recall_10  P_5     recip_rank  map
------  -----------  ---------  ------  ----------  ------
A       0.4395       0.4405     0.2304  0.5523      0.3040
B       0.4618       0.4776     0.2468  0.5704      0.3252
L       0.3991       0.4160     0.2168  0.5077      0.2702

[2] nDCG@10 ideal from qrels vs from the retrieved list (the 'local ideal' bug)
system  correct  local ideal  queries inflated
------  -------  -----------  ----------------
A       0.4395   0.5679       60.6%
B       0.4618   0.5917       60.4%
L       0.3991   0.5382       61.0%

[3] scoring chunks as if they were documents (system A, k=10)
metric       naive chunks  collapsed docs
-----------  ------------  --------------
P_10         0.2608        0.1474
recall_10    0.7954        0.4405
ndcg_cut_10  0.6865        0.4395
queries with naive recall@10 > 1: 145/500; unique docs in top-10 chunks: mean 5.60, min 3

[4] B times out on 6% of queries (absent from the run file)
policy                    B queries  A nDCG@10  B nDCG@10  B - A
------------------------  ---------  ---------  ---------  -------
skip (trec_eval default)  470        0.4395     0.4593     +0.0197
zero (trec_eval -c)       500        0.4395     0.4317     -0.0078

[5] hybrid search: RRF(A, L), k=60 -> exact score ties
queries with any tie: 498/500; tie group straddling rank 10: 194; max per-query nDCG@10 spread 0.3691
metric       pessimistic  expected  trec docid order  optimistic
-----------  -----------  --------  ----------------  ----------
ndcg_cut_10  0.4675       0.4735    0.4732            0.4795
P_5          0.2416       0.2474    0.2468            0.2532
recip_rank   0.5896       0.5958    0.5950            0.6019
same experiment, doc ids where relevant docs sort first (docid tie-break is biased):
metric       pessimistic  expected  trec docid order  optimistic
-----------  -----------  --------  ----------------  ----------
ndcg_cut_10  0.4587       0.4651    0.4710            0.4714

[6] is B better than A? nDCG@10, paired bootstrap 95% CI + randomization test
queries  delta    paired CI           p       unpaired CI         W/T/L
-------  -------  ------------------  ------  ------------------  -----------
50       -0.0240  [-0.0900, +0.0399]  0.4946  [-0.1553, +0.1115]  16/15/19
150      +0.0181  [-0.0166, +0.0530]  0.3076  [-0.0604, +0.0937]  61/38/51
500      +0.0223  [+0.0007, +0.0434]  0.0390  [-0.0199, +0.0641]  221/110/169

wrote qrels.txt, run_A_chunks.txt, run_A.txt, run_B.txt, run_rrf.txt to /tmp/rag16
```

The CLI works on any TREC files. Here it runs on the files the demo wrote:

```
$ rageval.py eval --qrels qrels.txt --run run_B.txt --missing skip
queries evaluated: 470 (missing policy: skip)
warning: 30 judged queries missing from run: q0015, q0022, q0043, q0045, q0064 ...
judged@10 coverage: 24.8% (unjudged docs count as non-relevant)
ndcg_cut_10  0.4593
recall_10    0.4726
P_5          0.2464
recip_rank   0.5684
map          0.3239

$ rageval.py eval --qrels qrels.txt --run run_A_chunks.txt -m ndcg_cut_10,recall_10
queries evaluated: 500 (missing policy: zero)
judged@10 coverage: 0.0% (unjudged docs count as non-relevant)
warning: no retrieved id is in qrels; chunk ids? try --chunk-sep '#'
ndcg_cut_10  0.0000
recall_10    0.0000

$ rageval.py compare --qrels qrels.txt --run-a run_A.txt --run-b run_B.txt
ndcg_cut_10 over 500 queries: A=0.4395 B=0.4317
delta B-A = -0.0078  95% CI [-0.0318, +0.0160]  p = 0.5151
per-query wins/ties/losses for B: 206/114/180
verdict: no detectable difference

$ rageval.py ties --qrels qrels.txt --run run_rrf.txt
metric       pessimistic  expected  trec      optimistic
ndcg_cut_10  0.4675       0.4735    0.4732    0.4795
P_5          0.2416       0.2474    0.2468    0.2532
recip_rank   0.5896       0.5958    0.5950    0.6019
```

Library use:

```python
import rageval as rv

m = "ndcg_cut_10"
res_a = rv.evaluate(qrels, rv.collapse_run(chunks_a), [m], missing="zero")
res_b = rv.evaluate(qrels, rv.collapse_run(chunks_b), [m], missing="zero")
cmp = rv.compare(
    {q: v[m] for q, v in res_a.per_query.items()}, {q: v[m] for q, v in res_b.per_query.items()}
)
print(cmp.delta, cmp.ci_low, cmp.ci_high, cmp.p_value, cmp.significant)
```

## Takeaways
- **IDCG comes from the qrels, never from the retrieved list.** The "local ideal"
  version only rewards ordering among the documents you already retrieved. A
  retriever that finds one of five relevant docs and ranks it first scores 1.0.
  Here it raised mean nDCG@10 by about 0.13 and inflated about 60% of queries.
  The inflation was almost the same for all three systems. That is why the bug survives:
  the system rankings still look plausible.
- **Evaluate at the unit your qrels are labelled at.** Scoring chunks against
  document-level labels produced recall@10 values above 1 on 29% of queries and
  inflated nDCG@10 from 0.44 to 0.69. The same data also shows a capacity problem.
  The top 10 chunks held only **5.6 distinct documents** on average, and as few as 3. Before buying a bigger context window, consider
  diversifying the chunks (one or two per document, or MMR).
- **A missing-query policy is part of the metric.** trec_eval drops judged
  queries absent from the run unless you pass `-c`. A 6% timeout rate on B turned
  a loss (−0.0078) into an apparent win (+0.0197). For production gating, count
  failures as 0 and track the timeout rate as its own SLO.
- **Hybrid search makes ties normal.** RRF produced ties in 498 of 500 queries, and
  194 queries had a tie group straddling rank 10. The mean barely moves with opaque ids
  (trec 0.4732 vs expected 0.4735). Individual queries swing by up to 0.37, which
  matters for per-query regression alerts. If doc ids correlate with relevance,
  docid tie-breaking silently picks the near-optimistic order (0.4710 vs
  expected 0.4651, optimistic 0.4714). Curated docs sharing a prefix and newer docs
  getting larger ids are both common ways this happens. Report the tie-aware expectation, or break ties with a second scorer.
- **Paired tests, and enough queries.** B's simulated advantage is real (+0.022
  over 500 queries, p = 0.039). With 50 queries the sample got the sign wrong,
  and with 150 the CI still spanned zero. The unpaired CI spans zero even at 500 queries,
  because per-query difficulty dominates the variance. As a rule of thumb, a gain of 1–2
  nDCG points needs hundreds of judged queries and a paired test.

## Limitations
- The benchmark is simulated. The score model is a stand-in for real retrievers, and
  the effect sizes depend on its parameters (documented in `simulate`). The
  metric implementations are the part that is checked against trec_eval.
- Only offline relevance metrics are covered. Online signals such as click-through, answer
  faithfulness and context precision (LLM-judged) are not included. Use an LLM-judge
  framework (RAGAS, module 08's eval gate) on top of retrieval metrics, not instead of them.
- Unjudged documents count as non-relevant. When judged@k coverage is low, this
  penalizes a new retriever for finding documents nobody labelled. Pool the top-k
  results of every system and get them judged, or use bpref or condensed lists.
- There is no tie-aware closed form for AP. Only its bounds are reported.
- The bootstrap is per-query i.i.d. If queries come in clusters (many paraphrases of one
  intent), resample by cluster instead.

## Next
- Add judgment pooling helpers: emit the unjudged top-k documents across systems as a labelling queue.
- Add LLM-judged graded qrels with an agreement check (Cohen's κ) against a human-labelled sample.
- Add a cluster bootstrap for paraphrase-heavy golden sets.
