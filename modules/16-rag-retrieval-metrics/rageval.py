#!/usr/bin/env python3
"""Retrieval-quality metrics for RAG: trec_eval-compatible recall@k, MRR, MAP and nDCG,
plus the evaluation traps that silently move those numbers.

* TREC qrels/run I/O and ranking with trec_eval semantics (score desc, ties broken by
  docid descending, the rank column ignored).
* Per-query metrics that operate on lists of relevance grades, so the same code scores a
  doc-level ranking and a naive chunk-level ranking with duplicate documents.
* Explicit handling of queries missing from the run (``skip`` = trec_eval default,
  ``zero`` = ``trec_eval -c``).
* Chunk -> document collapsing, reciprocal-rank fusion (RRF) for hybrid search.
* Tie-aware metrics: exact expected value over all orderings of tied scores, plus the
  optimistic/pessimistic bounds.
* Paired comparison of two retrievers: bootstrap CI on the mean per-query delta and a
  paired sign-flip randomization test.
* A seeded synthetic benchmark (``demo``) that measures how much each trap moves the result.

Standard library only.
"""

from __future__ import annotations

import argparse
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

Qrels = dict[str, dict[str, int]]
Run = dict[str, dict[str, float]]

DEFAULT_METRICS = ("ndcg_cut_10", "recall_10", "P_5", "recip_rank", "map")

# --------------------------------------------------------------------------- I/O


def parse_qrels(lines: Iterable[str]) -> Qrels:
    """Parse TREC qrels: ``qid iter docid rel`` per line."""
    out: dict[str, dict[str, int]] = defaultdict(dict)
    for n, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 4:
            raise ValueError(
                f"qrels line {n}: expected 'qid iter docid rel', got {len(parts)} fields"
            )
        qid, _it, docid, rel = parts
        try:
            out[qid][docid] = int(rel)
        except ValueError:
            raise ValueError(f"qrels line {n}: relevance {rel!r} is not an integer") from None
    return dict(out)


def parse_run(lines: Iterable[str]) -> Run:
    """Parse a TREC run: ``qid Q0 docid rank score tag``. The rank column is ignored
    (trec_eval ranks by score), and a document may appear only once per query."""
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for n, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 6:
            raise ValueError(
                f"run line {n}: expected 'qid Q0 docid rank score tag', got {len(parts)} fields"
            )
        qid, _q0, docid, _rank, score_s, _tag = parts
        score = float(score_s)
        if not math.isfinite(score):
            raise ValueError(f"run line {n}: non-finite score {score_s!r}")
        if docid in out[qid]:
            raise ValueError(
                f"run line {n}: duplicate docid {docid!r} for query {qid!r} "
                "(collapse chunks to documents first)"
            )
        out[qid][docid] = score
    return dict(out)


def format_run(run: Mapping[str, Mapping[str, float]], tag: str = "run") -> list[str]:
    lines = []
    for qid in sorted(run):
        for rank, doc in enumerate(rank_docs(run[qid]), 1):
            lines.append(f"{qid} Q0 {doc} {rank} {run[qid][doc]:.6f} {tag}")
    return lines


def format_qrels(qrels: Mapping[str, Mapping[str, int]]) -> list[str]:
    return [f"{q} 0 {d} {qrels[q][d]}" for q in sorted(qrels) for d in sorted(qrels[q])]


def rank_docs(scores: Mapping[str, float]) -> list[str]:
    """trec_eval order: score descending, ties broken by docid descending."""
    by_doc = sorted(scores, reverse=True)
    return sorted(by_doc, key=lambda d: -scores[d])


def tie_groups(scores: Mapping[str, float]) -> list[list[str]]:
    """Ranked documents grouped by exactly equal score, in rank order."""
    ranked = rank_docs(scores)
    return [list(g) for _, g in groupby(ranked, key=lambda d: scores[d])]


# ----------------------------------------------------------------------- metrics
# Each metric takes `rels`, the relevance grade of every ranked item in order
# (unjudged = 0, duplicates allowed), and `all_rels`, the grades of every judged
# document for the query. `level` is the minimum grade counted as relevant.


def _num_rel(all_rels: Sequence[int], level: int) -> int:
    return sum(1 for r in all_rels if r >= level)


def precision_at(rels: Sequence[int], k: int, level: int = 1) -> float:
    """P@k divides by k even when fewer than k items were retrieved (trec_eval P_k)."""
    return sum(1 for r in rels[:k] if r >= level) / k


def recall_at(rels: Sequence[int], all_rels: Sequence[int], k: int, level: int = 1) -> float:
    total = _num_rel(all_rels, level)
    return sum(1 for r in rels[:k] if r >= level) / total if total else 0.0


def success_at(rels: Sequence[int], k: int, level: int = 1) -> float:
    return 1.0 if any(r >= level for r in rels[:k]) else 0.0


def reciprocal_rank(rels: Sequence[int], level: int = 1, k: int | None = None) -> float:
    for i, r in enumerate(rels[:k] if k else rels, 1):
        if r >= level:
            return 1.0 / i
    return 0.0


def average_precision(
    rels: Sequence[int], all_rels: Sequence[int], level: int = 1, k: int | None = None
) -> float:
    """AP over the (optionally cut) ranking, normalized by ALL relevant docs in qrels."""
    total = _num_rel(all_rels, level)
    if not total:
        return 0.0
    hits, acc = 0, 0.0
    for i, r in enumerate(rels[:k] if k else rels, 1):
        if r >= level:
            hits += 1
            acc += hits / i
    return acc / total


def r_precision(rels: Sequence[int], all_rels: Sequence[int], level: int = 1) -> float:
    total = _num_rel(all_rels, level)
    return precision_at(rels, total, level) if total else 0.0


def _gain(rel: int, gain: str) -> float:
    if rel <= 0:
        return 0.0
    return float(rel) if gain == "linear" else 2.0**rel - 1.0


def _disc(pos: int) -> float:
    """Discount for 1-based position."""
    return 1.0 / math.log2(pos + 1)


def dcg(rels: Sequence[int], k: int | None = None, gain: str = "linear") -> float:
    return sum(_gain(r, gain) * _disc(i) for i, r in enumerate(rels[:k] if k else rels, 1))


def ndcg_at(
    rels: Sequence[int],
    all_rels: Sequence[int],
    k: int | None = None,
    gain: str = "linear",
    ideal_from: str = "qrels",
) -> float:
    """nDCG with trec_eval semantics: linear gain = grade (any grade > 0, independent of
    the relevance level), log2(rank+1) discount, ideal DCG from ALL judged documents.

    ``ideal_from="retrieved"`` reproduces a common bug: computing the ideal ranking by
    re-sorting the retrieved list, which forgives every relevant document never retrieved.
    """
    if ideal_from == "qrels":
        ideal = sorted(all_rels, reverse=True)
    elif ideal_from == "retrieved":
        ideal = sorted(rels, reverse=True)
    else:
        raise ValueError(f"ideal_from must be 'qrels' or 'retrieved', not {ideal_from!r}")
    idcg = dcg(ideal, k, gain)
    return dcg(rels, k, gain) / idcg if idcg > 0 else 0.0


_CUT = re.compile(r"^(P|recall|success|ndcg_cut|map_cut)_(\d+)$")
_PLAIN = {"map", "recip_rank", "Rprec", "ndcg"}


def validate_metric(name: str) -> str:
    m = _CUT.match(name)
    if (m and int(m.group(2)) > 0) or name in _PLAIN:
        return name
    raise ValueError(
        f"unknown metric {name!r}; use P_k, recall_k, success_k, ndcg_cut_k, map_cut_k, "
        "map, recip_rank, Rprec or ndcg"
    )


def metric_value(
    name: str, rels: Sequence[int], all_rels: Sequence[int], level: int = 1, gain: str = "linear"
) -> float:
    validate_metric(name)
    m = _CUT.match(name)
    if m:
        kind, k = m.group(1), int(m.group(2))
        if kind == "P":
            return precision_at(rels, k, level)
        if kind == "recall":
            return recall_at(rels, all_rels, k, level)
        if kind == "success":
            return success_at(rels, k, level)
        if kind == "ndcg_cut":
            return ndcg_at(rels, all_rels, k, gain)
        return average_precision(rels, all_rels, level, k)
    if name == "map":
        return average_precision(rels, all_rels, level)
    if name == "recip_rank":
        return reciprocal_rank(rels, level)
    if name == "Rprec":
        return r_precision(rels, all_rels, level)
    return ndcg_at(rels, all_rels, None, gain)


def grades(ranking: Sequence[str], qrels_q: Mapping[str, int]) -> list[int]:
    return [qrels_q.get(d, 0) for d in ranking]


def judged_coverage(
    qrels: Mapping[str, Mapping[str, int]], run: Mapping[str, Mapping[str, float]], k: int
) -> float:
    """Fraction of top-k retrieved documents (judged queries only) that carry any judgment.
    Low coverage means the metrics mostly measure the judging pool, not the retriever."""
    seen = judged = 0
    for q, scores in run.items():
        if q not in qrels:
            continue
        top = rank_docs(scores)[:k]
        seen += len(top)
        judged += sum(1 for d in top if d in qrels[q])
    return judged / seen if seen else 0.0


# ------------------------------------------------------------------- aggregation


@dataclass
class EvalResult:
    per_query: dict[str, dict[str, float]]
    means: dict[str, float]
    evaluated: int
    missing_from_run: list[str]  # judged queries the run has no results for
    unjudged_in_run: list[str]  # run queries with no qrels (always ignored)
    no_relevant: list[str]  # judged queries without any relevant document


def evaluate(
    qrels: Mapping[str, Mapping[str, int]],
    run: Mapping[str, Mapping[str, float]],
    metrics: Sequence[str] = DEFAULT_METRICS,
    *,
    missing: str = "skip",
    level: int = 1,
    gain: str = "linear",
) -> EvalResult:
    """Score a run against qrels.

    ``missing="skip"`` matches trec_eval's default: judged queries absent from the run are
    dropped from the mean, so a retriever that times out on its hardest queries looks
    better. ``missing="zero"`` matches ``trec_eval -c``: they count as 0.
    """
    if missing not in ("skip", "zero"):
        raise ValueError("missing must be 'skip' or 'zero'")
    for m in metrics:
        validate_metric(m)
    miss = sorted(q for q in qrels if q not in run)
    unjudged = sorted(q for q in run if q not in qrels)
    no_rel = sorted(q for q in qrels if _num_rel(list(qrels[q].values()), level) == 0)
    qids = sorted(q for q in qrels if q in run or missing == "zero")
    per: dict[str, dict[str, float]] = {}
    for q in qids:
        all_rels = list(qrels[q].values())
        rels = grades(rank_docs(run.get(q, {})), qrels[q])
        per[q] = {m: metric_value(m, rels, all_rels, level, gain) for m in metrics}
    means = {m: (statistics.fmean(per[q][m] for q in per) if per else 0.0) for m in metrics}
    return EvalResult(per, means, len(per), miss, unjudged, no_rel)


# ---------------------------------------------------------- chunks and hybrid search


def doc_of_chunk(chunk_id: str, sep: str = "#") -> str:
    return chunk_id.split(sep, 1)[0]


def collapse_chunks(
    scores: Mapping[str, float], doc_of: Callable[[str], str] = doc_of_chunk
) -> dict[str, float]:
    """Chunk scores -> document scores (max over a document's chunks)."""
    out: dict[str, float] = {}
    for cid, s in scores.items():
        d = doc_of(cid)
        if d not in out or s > out[d]:
            out[d] = s
    return out


def collapse_run(run: Mapping[str, Mapping[str, float]], sep: str = "#") -> Run:
    return {q: collapse_chunks(s, lambda c: doc_of_chunk(c, sep)) for q, s in run.items()}


def naive_chunk_grades(
    chunk_scores: Mapping[str, float], qrels_q: Mapping[str, int], sep: str = "#"
) -> list[int]:
    """What a hand-rolled eval often does: label each retrieved chunk with its document's
    grade and keep the duplicates."""
    return [qrels_q.get(doc_of_chunk(c, sep), 0) for c in rank_docs(chunk_scores)]


def rrf(rankings: Sequence[Mapping[str, float]], k: int = 60) -> dict[str, float]:
    """Reciprocal-rank fusion (Cormack et al., 2009): score(d) = sum 1 / (k + rank_i(d))."""
    out: dict[str, float] = defaultdict(float)
    for scores in rankings:
        for rank, d in enumerate(rank_docs(scores), 1):
            out[d] += 1.0 / (k + rank)
    return dict(out)


def truncate(scores: Mapping[str, float], depth: int) -> dict[str, float]:
    return {d: scores[d] for d in rank_docs(scores)[:depth]}


# ------------------------------------------------------------------- tie-awareness

TIE_AWARE = ("P", "recall", "success", "ndcg_cut", "recip_rank")


def tie_aware(
    name: str,
    scores: Mapping[str, float],
    qrels_q: Mapping[str, int],
    level: int = 1,
    gain: str = "linear",
) -> float:
    """Exact expected metric over all orderings of tied documents (each tie group
    permuted uniformly at random). Supported: P_k, recall_k, success_k, ndcg_cut_k,
    recip_rank. Linear metrics use E[hits in slot range] = r * overlap / n; RR and
    success use the hypergeometric distribution of the first relevant position."""
    validate_metric(name)
    m = _CUT.match(name)
    kind, k = (m.group(1), int(m.group(2))) if m else (name, None)
    if kind not in TIE_AWARE:
        raise ValueError(f"tie-aware value not implemented for {name!r}")
    all_rels = list(qrels_q.values())
    groups = [[qrels_q.get(d, 0) for d in g] for g in tie_groups(scores)]
    if kind in ("P", "recall"):
        hits, start = 0.0, 1
        for g in groups:
            n, r = len(g), sum(1 for x in g if x >= level)
            inside = max(0, min(start + n - 1, k) - start + 1)
            hits += r * inside / n
            start += n
        if kind == "P":
            return hits / k
        total = _num_rel(all_rels, level)
        return hits / total if total else 0.0
    if kind == "ndcg_cut":
        idcg = dcg(sorted(all_rels, reverse=True), k, gain)
        if idcg <= 0:
            return 0.0
        exp, start = 0.0, 1
        for g in groups:
            n = len(g)
            mean_gain = sum(_gain(x, gain) for x in g) / n
            exp += mean_gain * sum(_disc(p) for p in range(start, min(start + n - 1, k) + 1))
            start += n
        return exp / idcg
    start = 1
    for g in groups:
        n, r = len(g), sum(1 for x in g if x >= level)
        if r:
            if kind == "success":
                if start > k:
                    return 0.0
                # P(none of the r relevant docs lands in the m slots inside the cutoff)
                m = min(n, k - start + 1)
                return 1.0 - math.comb(n - r, m) / math.comb(n, m)
            denom = math.comb(n, r)
            # P(first relevant at offset j) = C(n-1-j, r-1) / C(n, r)
            return sum(math.comb(n - 1 - j, r - 1) / denom / (start + j) for j in range(n - r + 1))
        start += n
    return 0.0


def tie_bounds(
    name: str,
    scores: Mapping[str, float],
    qrels_q: Mapping[str, int],
    level: int = 1,
    gain: str = "linear",
) -> tuple[float, float]:
    """(pessimistic, optimistic): relevant documents last / first within every tie group."""
    all_rels = list(qrels_q.values())
    groups = [[qrels_q.get(d, 0) for d in g] for g in tie_groups(scores)]
    worst = [x for g in groups for x in sorted(g)]
    best = [x for g in groups for x in sorted(g, reverse=True)]
    return (
        metric_value(name, worst, all_rels, level, gain),
        metric_value(name, best, all_rels, level, gain),
    )


# -------------------------------------------------------------- paired comparison


@dataclass
class Comparison:
    n: int
    mean_a: float
    mean_b: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    wins: int
    ties: int
    losses: int

    @property
    def significant(self) -> bool:
        return self.ci_low > 0 or self.ci_high < 0


def _percentile(sorted_xs: Sequence[float], q: float) -> float:
    pos = q * (len(sorted_xs) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (pos - lo)


def compare(
    per_a: Mapping[str, float],
    per_b: Mapping[str, float],
    *,
    n_boot: int = 10_000,
    n_perm: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    eps: float = 1e-12,
) -> Comparison:
    """Paired comparison of B against A on the same queries.

    CI: percentile bootstrap of the mean per-query delta (B - A).
    p-value: two-sided paired randomization test (random sign flips of each delta),
    with the +1 correction so p is never 0.
    """
    if set(per_a) != set(per_b):
        diff = sorted(set(per_a) ^ set(per_b))
        raise ValueError(f"runs were scored on different queries, e.g. {diff[:5]}")
    if not per_a:
        raise ValueError("no queries to compare")
    qids = sorted(per_a)
    deltas = [per_b[q] - per_a[q] for q in qids]
    n = len(deltas)
    obs = statistics.fmean(deltas)
    rng = random.Random(seed)
    boots = sorted(statistics.fmean(rng.choices(deltas, k=n)) for _ in range(n_boot))
    lo, hi = _percentile(boots, alpha / 2), _percentile(boots, 1 - alpha / 2)
    extreme = 0
    for _ in range(n_perm):
        bits = rng.getrandbits(n)
        s = sum(d if (bits >> i) & 1 else -d for i, d in enumerate(deltas))
        if abs(s / n) >= abs(obs) - eps:
            extreme += 1
    p = (extreme + 1) / (n_perm + 1)
    return Comparison(
        n=n,
        mean_a=statistics.fmean(per_a[q] for q in qids),
        mean_b=statistics.fmean(per_b[q] for q in qids),
        delta=obs,
        ci_low=lo,
        ci_high=hi,
        p_value=p,
        wins=sum(1 for d in deltas if d > eps),
        ties=sum(1 for d in deltas if abs(d) <= eps),
        losses=sum(1 for d in deltas if d < -eps),
    )


def unpaired_ci(
    xs_a: Sequence[float],
    xs_b: Sequence[float],
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap CI of mean(B) - mean(A) resampling each side independently, i.e. ignoring
    that both systems answered the same queries. Shown only for contrast."""
    rng = random.Random(seed)
    boots = sorted(
        statistics.fmean(rng.choices(xs_b, k=len(xs_b)))
        - statistics.fmean(rng.choices(xs_a, k=len(xs_a)))
        for _ in range(n_boot)
    )
    return _percentile(boots, alpha / 2), _percentile(boots, 1 - alpha / 2)


# --------------------------------------------------------------- synthetic bench


@dataclass
class Bench:
    qrels: Qrels
    chunks: dict[str, Run]  # system -> chunk-level run (top `depth` chunks per query)


def simulate(
    n_queries: int = 500,
    *,
    seed: int = 7,
    distractors: int = 150,
    judged_negatives: int = 15,
    depth: int = 20,
    systems: Mapping[str, float] | None = None,
    opaque_ids: bool = True,
) -> Bench:
    """Seeded synthetic RAG benchmark.

    Each query has 1-6 relevant documents graded 1-3 plus `distractors` non-relevant
    ones, of which `judged_negatives` carry an explicit 0 judgment. Document ids are
    random hex so that docid tie-breaking is not correlated with relevance (unless
    `opaque_ids=False`, where relevant ids `-r*` sort above distractors `-n*`, i.e.
    trec_eval's docid-descending tie-break favors them). Each document is split
    into 1-4 chunks. A system's chunk score is

        difficulty_q * signal_sys * grade + 0.7 * z_doc + 0.7 * e_sys + 0.25 * e_chunk

    `difficulty_q` and `z_doc` are shared by every system, so per-query results are
    correlated across systems the way real retrievers are. Each system returns its top
    `depth` chunks, as a vector database would.
    """
    systems = dict(systems or {"A": 1.0, "B": 1.05, "L": 0.9})
    rng = random.Random(seed)
    qrels: Qrels = {}
    chunks: dict[str, Run] = {s: {} for s in systems}
    for i in range(n_queries):
        q = f"q{i:04d}"
        n_rel = rng.randint(1, 6)
        docs: dict[str, int] = {}
        for j in range(n_rel + distractors):
            if opaque_ids:
                d = f"{q}-{rng.getrandbits(40):010x}"
                while d in docs:
                    d = f"{q}-{rng.getrandbits(40):010x}"
            else:
                d = f"{q}-r{j}" if j < n_rel else f"{q}-n{j - n_rel:03d}"
            docs[d] = rng.choices([1, 2, 3], weights=[5, 3, 2])[0] if j < n_rel else 0
        qrels[q] = {d: g for d, g in docs.items() if g > 0}
        negatives = [d for d, g in docs.items() if g == 0]
        for d in negatives[:judged_negatives]:
            qrels[q][d] = 0
        difficulty = rng.uniform(0.3, 1.5)
        z = {d: rng.gauss(0, 1) for d in docs}
        n_chunks = {d: rng.randint(1, 4) for d in docs}
        for sys_name, signal in systems.items():
            scores: dict[str, float] = {}
            for d, g in docs.items():
                base = difficulty * signal * g + 0.7 * z[d] + 0.7 * rng.gauss(0, 1)
                for c in range(n_chunks[d]):
                    scores[f"{d}#{c}"] = base + 0.25 * rng.gauss(0, 1)
            chunks[sys_name][q] = truncate(scores, depth)
    return Bench(qrels, chunks)


# ----------------------------------------------------------------------- reports


def _fmt_table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    cells = [[str(h) for h in header]] + [
        [f"{c:.4f}" if isinstance(c, float) else str(c) for c in r] for r in rows
    ]
    widths = [max(len(r[i]) for r in cells) for i in range(len(header))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)) for r in cells]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def _subset(per: Mapping[str, dict[str, float]], qids: Sequence[str], m: str) -> dict[str, float]:
    return {q: per[q][m] for q in qids}


def run_demo(n_queries: int = 500, seed: int = 7, write_dir: str | None = None) -> str:
    bench = simulate(n_queries, seed=seed)
    qrels = bench.qrels
    docrun = {s: collapse_run(r) for s, r in bench.chunks.items()}
    out: list[str] = []
    p = out.append
    n_rel = statistics.fmean(_num_rel(list(v.values()), 1) for v in qrels.values())
    p(f"synthetic bench: {len(qrels)} queries, {n_rel:.2f} relevant docs/query")
    p("each system returns its top-20 chunks")

    # B times out on 6% of queries: those queries simply never reach the run file.
    rng = random.Random(seed + 1)
    timeouts = set(rng.sample(sorted(qrels), round(0.06 * len(qrels))))
    run_b_flaky = {q: s for q, s in docrun["B"].items() if q not in timeouts}

    metrics = ["ndcg_cut_10", "recall_10", "P_5", "recip_rank", "map"]
    res = {s: evaluate(qrels, docrun[s], metrics, missing="zero") for s in ("A", "B", "L")}
    p("\n[1] doc-level metrics (chunks collapsed to documents, missing queries = 0)")
    p(_fmt_table(["system", *metrics], [[s, *[res[s].means[m] for m in metrics]] for s in res]))

    # [2] ideal DCG from the retrieved list instead of qrels
    p("\n[2] nDCG@10 ideal from qrels vs from the retrieved list (the 'local ideal' bug)")
    rows = []
    for s in ("A", "B", "L"):
        good, bad, inflated = [], [], 0
        for q, scores in docrun[s].items():
            rels = grades(rank_docs(scores), qrels[q])
            all_rels = list(qrels[q].values())
            g, b = ndcg_at(rels, all_rels, 10), ndcg_at(rels, all_rels, 10, ideal_from="retrieved")
            good.append(g)
            bad.append(b)
            inflated += b > g + 1e-12
        rows.append(
            [s, statistics.fmean(good), statistics.fmean(bad), f"{100 * inflated / len(good):.1f}%"]
        )
    p(_fmt_table(["system", "correct", "local ideal", "queries inflated"], rows))

    # [3] chunk duplicates
    p("\n[3] scoring chunks as if they were documents (system A, k=10)")
    naive: dict[str, list[float]] = defaultdict(list)
    uniq, over = [], 0
    for q, cs in bench.chunks["A"].items():
        rels = naive_chunk_grades(cs, qrels[q])
        all_rels = list(qrels[q].values())
        naive["P_10"].append(precision_at(rels, 10))
        r10 = recall_at(rels, all_rels, 10)
        naive["recall_10"].append(r10)
        over += r10 > 1 + 1e-12
        naive["ndcg_cut_10"].append(ndcg_at(rels, all_rels, 10))
        uniq.append(len({doc_of_chunk(c) for c in rank_docs(cs)[:10]}))
    doc10 = evaluate(qrels, docrun["A"], ["P_10", "recall_10", "ndcg_cut_10"], missing="zero")
    p(
        _fmt_table(
            ["metric", "naive chunks", "collapsed docs"],
            [[m, statistics.fmean(naive[m]), doc10.means[m]] for m in naive],
        )
    )
    p(
        f"queries with naive recall@10 > 1: {over}/{len(uniq)}; "
        f"unique docs in top-10 chunks: mean {statistics.fmean(uniq):.2f}, min {min(uniq)}"
    )

    # [4] missing queries
    p("\n[4] B times out on 6% of queries (absent from the run file)")
    rows = []
    for policy in ("skip", "zero"):
        ea = evaluate(qrels, docrun["A"], ["ndcg_cut_10"], missing=policy)
        eb = evaluate(qrels, run_b_flaky, ["ndcg_cut_10"], missing=policy)
        da, db = ea.means["ndcg_cut_10"], eb.means["ndcg_cut_10"]
        label = "skip (trec_eval default)" if policy == "skip" else "zero (trec_eval -c)"
        rows.append([label, eb.evaluated, da, db, f"{db - da:+.4f}"])
    p(_fmt_table(["policy", "B queries", "A nDCG@10", "B nDCG@10", "B - A"], rows))

    # [5] ties under RRF
    p("\n[5] hybrid search: RRF(A, L), k=60 -> exact score ties")
    fused = {q: rrf([docrun["A"][q], docrun["L"][q]]) for q in qrels}
    tie_metrics = ["ndcg_cut_10", "P_5", "recip_rank"]
    acc: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in tie_metrics}
    crossing, spreads = 0, []
    for q, scores in fused.items():
        groups = tie_groups(scores)
        pos, crosses = 0, False
        for g in groups:
            if pos < 10 < pos + len(g) and len(g) > 1:
                crosses = True
            pos += len(g)
        crossing += crosses
        rels = grades(rank_docs(scores), qrels[q])
        all_rels = list(qrels[q].values())
        for m in tie_metrics:
            lo, hi = tie_bounds(m, scores, qrels[q])
            acc[m]["pessimistic"].append(lo)
            acc[m]["expected"].append(tie_aware(m, scores, qrels[q]))
            acc[m]["trec docid order"].append(metric_value(m, rels, all_rels))
            acc[m]["optimistic"].append(hi)
            if m == "ndcg_cut_10":
                spreads.append(hi - lo)
    multi = sum(1 for s in fused.values() if any(len(g) > 1 for g in tie_groups(s)))
    p(
        f"queries with any tie: {multi}/{len(fused)}; tie group straddling rank 10: {crossing}; "
        f"max per-query nDCG@10 spread {max(spreads):.4f}"
    )
    cols = ["pessimistic", "expected", "trec docid order", "optimistic"]
    p(
        _fmt_table(
            ["metric", *cols],
            [[m, *[statistics.fmean(acc[m][c]) for c in cols]] for m in tie_metrics],
        )
    )
    # Same bench, but ids where relevant docs sort above distractors (e.g. curated docs
    # share a prefix, or newer docs get larger ids): docid tie-breaking is now biased.
    biased = simulate(n_queries, seed=seed, opaque_ids=False)
    bdoc = {s: collapse_run(r) for s, r in biased.chunks.items()}
    cols_b: dict[str, list[float]] = defaultdict(list)
    for q in biased.qrels:
        scores = rrf([bdoc["A"][q], bdoc["L"][q]])
        lo, hi = tie_bounds("ndcg_cut_10", scores, biased.qrels[q])
        rels = grades(rank_docs(scores), biased.qrels[q])
        cols_b["pessimistic"].append(lo)
        cols_b["expected"].append(tie_aware("ndcg_cut_10", scores, biased.qrels[q]))
        cols_b["trec docid order"].append(ndcg_at(rels, list(biased.qrels[q].values()), 10))
        cols_b["optimistic"].append(hi)
    p("same experiment, doc ids where relevant docs sort first (docid tie-break is biased):")
    p(
        _fmt_table(
            ["metric", *cols], [["ndcg_cut_10", *[statistics.fmean(cols_b[c]) for c in cols]]]
        )
    )

    # [6] significance vs number of queries
    p("\n[6] is B better than A? nDCG@10, paired bootstrap 95% CI + randomization test")
    order = sorted(qrels)
    random.Random(seed + 2).shuffle(order)
    rows = []
    for n in (50, 150, len(order)):
        sub = order[:n]
        a = _subset(res["A"].per_query, sub, "ndcg_cut_10")
        b = _subset(res["B"].per_query, sub, "ndcg_cut_10")
        c = compare(a, b, seed=seed)
        ulo, uhi = unpaired_ci(list(a.values()), list(b.values()), seed=seed)
        rows.append(
            [
                n,
                f"{c.delta:+.4f}",
                f"[{c.ci_low:+.4f}, {c.ci_high:+.4f}]",
                f"{c.p_value:.4f}",
                f"[{ulo:+.4f}, {uhi:+.4f}]",
                f"{c.wins}/{c.ties}/{c.losses}",
            ]
        )
    p(_fmt_table(["queries", "delta", "paired CI", "p", "unpaired CI", "W/T/L"], rows))

    if write_dir:
        d = Path(write_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "qrels.txt").write_text("\n".join(format_qrels(qrels)) + "\n")
        (d / "run_A_chunks.txt").write_text("\n".join(format_run(bench.chunks["A"], "A")) + "\n")
        (d / "run_A.txt").write_text("\n".join(format_run(docrun["A"], "A")) + "\n")
        (d / "run_B.txt").write_text("\n".join(format_run(run_b_flaky, "B")) + "\n")
        (d / "run_rrf.txt").write_text("\n".join(format_run(fused, "rrf")) + "\n")
        p(f"\nwrote qrels.txt, run_A_chunks.txt, run_A.txt, run_B.txt, run_rrf.txt to {d}")
    return "\n".join(out)


# --------------------------------------------------------------------------- CLI


def _load(path: str, parser: Callable[[Iterable[str]], dict]) -> dict:
    with open(path) as f:
        return parser(f)


def _cmd_eval(a: argparse.Namespace) -> int:
    qrels = _load(a.qrels, parse_qrels)
    run = _load(a.run, parse_run) if not a.chunk_sep else _load_chunk_run(a.run, a.chunk_sep)
    res = evaluate(qrels, run, a.metrics, missing=a.missing, level=a.level)
    if a.per_query:
        for q in sorted(res.per_query):
            print(q, " ".join(f"{m}={res.per_query[q][m]:.4f}" for m in a.metrics))
    print(f"queries evaluated: {res.evaluated} (missing policy: {a.missing})")
    for label, xs in (
        ("judged queries missing from run", res.missing_from_run),
        ("run queries without qrels (ignored)", res.unjudged_in_run),
        ("judged queries with no relevant doc", res.no_relevant),
    ):
        if xs:
            print(f"warning: {len(xs)} {label}: {', '.join(xs[:5])}{' ...' if len(xs) > 5 else ''}")
    cov = judged_coverage(qrels, run, 10)
    print(f"judged@10 coverage: {100 * cov:.1f}% (unjudged docs count as non-relevant)")
    if cov == 0:
        print("warning: no retrieved id is in qrels; chunk ids? try --chunk-sep '#'")
    width = max(len(m) for m in a.metrics)
    for m in a.metrics:
        print(f"{m.ljust(width)}  {res.means[m]:.4f}")
    return 0


def _load_chunk_run(path: str, sep: str) -> Run:
    """Chunk runs may legitimately repeat a document; parse then collapse."""
    raw: dict[str, dict[str, float]] = defaultdict(dict)
    with open(path) as f:
        for n, line in enumerate(f, 1):
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            if len(parts) != 6:
                raise ValueError(f"run line {n}: expected 6 fields, got {len(parts)}")
            raw[parts[0]][parts[2]] = float(parts[4])
    return collapse_run(raw, sep)


def _cmd_compare(a: argparse.Namespace) -> int:
    qrels = _load(a.qrels, parse_qrels)
    load = (
        (lambda p: _load_chunk_run(p, a.chunk_sep))
        if a.chunk_sep
        else (lambda p: _load(p, parse_run))
    )
    ra = evaluate(qrels, load(a.run_a), [a.metric], missing=a.missing)
    rb = evaluate(qrels, load(a.run_b), [a.metric], missing=a.missing)
    common = sorted(set(ra.per_query) & set(rb.per_query))
    if len(common) != len(ra.per_query) or len(common) != len(rb.per_query):
        print(
            f"warning: comparing on {len(common)} shared queries "
            f"(A has {len(ra.per_query)}, B has {len(rb.per_query)}); use --missing zero",
        )
    c = compare(
        _subset(ra.per_query, common, a.metric),
        _subset(rb.per_query, common, a.metric),
        seed=a.seed,
    )
    print(f"{a.metric} over {c.n} queries: A={c.mean_a:.4f} B={c.mean_b:.4f}")
    ci = f"[{c.ci_low:+.4f}, {c.ci_high:+.4f}]"
    print(f"delta B-A = {c.delta:+.4f}  95% CI {ci}  p = {c.p_value:.4f}")
    print(f"per-query wins/ties/losses for B: {c.wins}/{c.ties}/{c.losses}")
    verdict = (
        "B is better"
        if c.ci_low > 0
        else "B is worse"
        if c.ci_high < 0
        else "no detectable difference"
    )
    print(f"verdict: {verdict}")
    return 0


def _cmd_ties(a: argparse.Namespace) -> int:
    qrels = _load(a.qrels, parse_qrels)
    run = _load(a.run, parse_run)
    qids = sorted(q for q in qrels if q in run)
    width = max(len(m) for m in a.metrics)
    print(f"{'metric'.ljust(width)}  pessimistic  expected  trec      optimistic")
    for m in a.metrics:
        lo = ex = tr = hi = 0.0
        for q in qids:
            b = tie_bounds(m, run[q], qrels[q])
            lo += b[0]
            hi += b[1]
            ex += tie_aware(m, run[q], qrels[q])
            tr += metric_value(m, grades(rank_docs(run[q]), qrels[q]), list(qrels[q].values()))
        n = len(qids) or 1
        print(f"{m.ljust(width)}  {lo / n:.4f}       {ex / n:.4f}    {tr / n:.4f}    {hi / n:.4f}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def metric_list(s: str) -> list[str]:
        return [validate_metric(m) for m in s.split(",") if m]

    e = sub.add_parser("eval", help="score a TREC run against qrels")
    e.add_argument("--qrels", required=True)
    e.add_argument("--run", required=True)
    e.add_argument("-m", "--metrics", type=metric_list, default=list(DEFAULT_METRICS))
    e.add_argument("--missing", choices=["skip", "zero"], default="zero")
    e.add_argument("--level", type=int, default=1, help="minimum grade counted as relevant")
    e.add_argument("--chunk-sep", help="collapse chunk ids 'doc<sep>n' to documents first")
    e.add_argument("--per-query", action="store_true")
    e.set_defaults(fn=_cmd_eval)

    c = sub.add_parser("compare", help="paired significance test of run B vs run A")
    c.add_argument("--qrels", required=True)
    c.add_argument("--run-a", required=True)
    c.add_argument("--run-b", required=True)
    c.add_argument("-m", "--metric", type=validate_metric, default="ndcg_cut_10")
    c.add_argument("--missing", choices=["skip", "zero"], default="zero")
    c.add_argument("--chunk-sep")
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(fn=_cmd_compare)

    t = sub.add_parser("ties", help="how much do score ties move the metrics?")
    t.add_argument("--qrels", required=True)
    t.add_argument("--run", required=True)
    t.add_argument(
        "-m", "--metrics", type=metric_list, default=["ndcg_cut_10", "P_5", "recip_rank"]
    )
    t.set_defaults(fn=_cmd_ties)

    d = sub.add_parser("demo", help="run the synthetic benchmark experiments")
    d.add_argument("--queries", type=int, default=500)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--write-dir")
    d.set_defaults(fn=lambda a: print(run_demo(a.queries, a.seed, a.write_dir)) or 0)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
