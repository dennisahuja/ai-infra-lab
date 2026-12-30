import itertools
import math
import os
import random
import statistics

import pytest
import rageval as rv

# Values below were produced by trec_eval (via pytrec_eval 0.5) on the same input.
QRELS = {"q1": {"a": 1, "b": 0, "c": 2, "z": 1}, "q2": {"x": 0, "y": 0}, "q3": {"m": 1}}
RUN = {"q1": {"a": 0.5, "b": 0.5, "c": 0.5, "d": 0.1}, "q2": {"x": 1.0}, "q4": {"k": 1.0}}
TREC_Q1 = {
    "P_1": 1.0,
    "P_2": 0.5,
    "Rprec": 0.6666666666666666,
    "map": 0.5555555555555555,
    "map_cut_2": 0.3333333333333333,
    "ndcg": 0.7984848580994974,
    "ndcg_cut_10": 0.7984848580994974,
    "ndcg_cut_2": 0.7601875334318685,
    "recall_2": 0.3333333333333333,
    "recip_rank": 1.0,
    "success_1": 1.0,
}


# ------------------------------------------------------------------ parsing / ranking


def test_parse_qrels_and_run_roundtrip():
    qrels = rv.parse_qrels(["# comment", "q1 0 d1 2", "q1 0 d2 0", "", "q2 0 d9 1"])
    assert qrels == {"q1": {"d1": 2, "d2": 0}, "q2": {"d9": 1}}
    run = rv.parse_run(["q1 Q0 d2 1 0.9 sys", "q1 Q0 d1 2 0.4 sys"])
    assert rv.parse_run(rv.format_run(run)) == run
    assert rv.parse_qrels(rv.format_qrels(qrels)) == qrels


@pytest.mark.parametrize(
    "line, msg",
    [
        ("q1 Q0 d1 1 0.5", "got 5 fields"),
        ("q1 Q0 d1 1 nan sys", "non-finite"),
    ],
)
def test_parse_run_rejects_bad_lines(line, msg):
    with pytest.raises(ValueError, match=msg):
        rv.parse_run([line])


def test_parse_run_rejects_duplicate_docs():
    with pytest.raises(ValueError, match="duplicate docid"):
        rv.parse_run(["q1 Q0 d1 1 0.9 s", "q1 Q0 d1 2 0.8 s"])


def test_parse_qrels_rejects_bad_lines():
    with pytest.raises(ValueError, match="4 fields|expected"):
        rv.parse_qrels(["q1 d1 1"])
    with pytest.raises(ValueError, match="not an integer"):
        rv.parse_qrels(["q1 0 d1 high"])


def test_rank_column_is_ignored_and_ties_break_by_docid_descending():
    run = rv.parse_run(["q Q0 a 1 1.0 s", "q Q0 b 2 1.0 s", "q Q0 c 3 2.0 s"])
    assert rv.rank_docs(run["q"]) == ["c", "b", "a"]
    assert rv.tie_groups(run["q"]) == [["c"], ["b", "a"]]


# --------------------------------------------------------------------------- metrics


def test_matches_trec_eval_golden_values():
    res = rv.evaluate(QRELS, RUN, list(TREC_Q1))
    for m, want in TREC_Q1.items():
        assert res.per_query["q1"][m] == pytest.approx(want, abs=1e-12), m
    # q2 has judgments but no relevant document: scored, all zeros (trec_eval does the same)
    assert all(v == 0.0 for v in res.per_query["q2"].values())
    assert res.no_relevant == ["q2"]


def test_query_set_semantics():
    skip = rv.evaluate(QRELS, RUN, ["P_1"], missing="skip")
    zero = rv.evaluate(QRELS, RUN, ["P_1"], missing="zero")
    assert sorted(skip.per_query) == ["q1", "q2"]  # q3 missing, q4 unjudged
    assert sorted(zero.per_query) == ["q1", "q2", "q3"]
    assert zero.per_query["q3"]["P_1"] == 0.0
    assert skip.missing_from_run == ["q3"] and skip.unjudged_in_run == ["q4"]
    assert skip.means["P_1"] == pytest.approx(0.5)
    assert zero.means["P_1"] == pytest.approx(1 / 3)


def test_hand_computed_ndcg_and_gain_variants():
    rels, all_rels = [3, 0, 2], [3, 2, 1]
    dcg = 3 + 0 + 2 / math.log2(4)
    idcg = 3 + 2 / math.log2(3) + 1 / math.log2(4)
    assert rv.ndcg_at(rels, all_rels, 3) == pytest.approx(dcg / idcg)
    exp_dcg = 7 + 3 / 2
    exp_idcg = 7 + 3 / math.log2(3) + 1 / 2
    assert rv.ndcg_at(rels, all_rels, 3, gain="exp") == pytest.approx(exp_dcg / exp_idcg)
    with pytest.raises(ValueError):
        rv.ndcg_at(rels, all_rels, 3, ideal_from="nope")


def test_local_ideal_bug_forgives_unretrieved_relevant_docs():
    # one of three relevant docs retrieved, at rank 1
    rels, all_rels = [1], [1, 1, 1]
    assert rv.ndcg_at(rels, all_rels, 10, ideal_from="retrieved") == 1.0
    assert rv.ndcg_at(rels, all_rels, 10) == pytest.approx(1 / (1 + 1 / math.log2(3) + 0.5))


def test_relevance_level_applies_to_binary_metrics_not_ndcg():
    # matches trec_eval -l 2: P/recall use the level, nDCG uses raw grades
    qrels = {"q": {"a": 1, "b": 2}}
    run = {"q": {"a": 1.0, "b": 0.5}}
    res = rv.evaluate(qrels, run, ["P_1", "recall_2", "ndcg_cut_2"], level=2)
    assert res.per_query["q"] == pytest.approx(
        {"P_1": 0.0, "recall_2": 1.0, "ndcg_cut_2": 0.8597186998521972}
    )


def test_judged_coverage():
    assert rv.judged_coverage(QRELS, RUN, 10) == pytest.approx(4 / 5)  # d unjudged, q4 ignored


def test_precision_divides_by_k_even_for_short_lists():
    assert rv.precision_at([1], 5) == 0.2


def test_ap_cut_and_rprec():
    rels, all_rels = [1, 0, 1, 1], [1, 1, 1, 1]
    assert rv.average_precision(rels, all_rels) == pytest.approx((1 + 2 / 3 + 3 / 4) / 4)
    assert rv.average_precision(rels, all_rels, k=2) == pytest.approx(1 / 4)
    assert rv.r_precision(rels, all_rels) == pytest.approx(3 / 4)
    assert rv.reciprocal_rank([0, 0, 1]) == pytest.approx(1 / 3)
    assert rv.reciprocal_rank([0, 0, 1], k=2) == 0.0


@pytest.mark.parametrize("bad", ["P_0", "ndcg_cut", "recall@10", "mrr"])
def test_unknown_metric_names_rejected(bad):
    with pytest.raises(ValueError, match="unknown metric"):
        rv.validate_metric(bad)


# -------------------------------------------------------------------- chunks / RRF


def test_collapse_chunks_keeps_max_and_naive_scoring_double_counts():
    chunks = {"d1#0": 0.9, "d1#1": 0.8, "d2#0": 0.7, "d1#2": 0.6}
    assert rv.collapse_chunks(chunks) == {"d1": 0.9, "d2": 0.7}
    qrels_q = {"d1": 1, "d3": 1}
    naive = rv.naive_chunk_grades(chunks, qrels_q)
    assert naive == [1, 1, 0, 1]
    assert rv.recall_at(naive, list(qrels_q.values()), 4) == 1.5  # impossible value
    doc = rv.grades(rv.rank_docs(rv.collapse_chunks(chunks)), qrels_q)
    assert rv.recall_at(doc, list(qrels_q.values()), 4) == 0.5


def test_rrf_formula_and_exact_ties():
    a = {"x": 3.0, "y": 2.0, "z": 1.0}
    b = {"y": 9.0, "w": 8.0}
    fused = rv.rrf([a, b], k=60)
    assert fused["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["x"] == 1 / 61
    # a doc found only at rank r of one list ties exactly with a doc found only at rank r
    # of the other list
    fused2 = rv.rrf([{"p": 1.0}, {"q": 1.0}])
    assert fused2["p"] == fused2["q"]


# -------------------------------------------------------------------- tie-awareness


def _brute(name, scores, qrels_q):
    """Average metric over every ordering of each tie group."""
    groups = rv.tie_groups(scores)
    all_rels = list(qrels_q.values())
    vals = []
    for perm in itertools.product(*(itertools.permutations(g) for g in groups)):
        ranking = [d for g in perm for d in g]
        vals.append(rv.metric_value(name, rv.grades(ranking, qrels_q), all_rels))
    return statistics.fmean(vals), min(vals), max(vals)


@pytest.mark.parametrize("seed", range(40))
def test_tie_aware_matches_brute_force(seed):
    rng = random.Random(seed)
    docs = [f"d{i}" for i in range(rng.randint(3, 8))]
    scores = {d: float(rng.randint(0, 2)) for d in docs}
    qrels_q = {d: rng.choice([0, 0, 1, 2, 3]) for d in docs if rng.random() < 0.8}
    qrels_q.setdefault("unretrieved", rng.choice([0, 1]))
    for name in ["P_3", "recall_2", "success_2", "ndcg_cut_3", "ndcg_cut_10", "recip_rank"]:
        mean, lo, hi = _brute(name, scores, qrels_q)
        assert rv.tie_aware(name, scores, qrels_q) == pytest.approx(mean, abs=1e-12), name
        assert rv.tie_bounds(name, scores, qrels_q) == pytest.approx((lo, hi), abs=1e-12), name
    mean, lo, hi = _brute("map", scores, qrels_q)
    assert rv.tie_bounds("map", scores, qrels_q) == pytest.approx((lo, hi), abs=1e-12)


def test_tie_aware_rejects_unsupported_metric():
    with pytest.raises(ValueError, match="not implemented"):
        rv.tie_aware("map", {"a": 1.0}, {"a": 1})


def test_tie_aware_without_ties_equals_plain_metric():
    scores = {"a": 3.0, "b": 2.0, "c": 1.0}
    qrels_q = {"a": 0, "b": 2, "c": 1, "e": 3}
    for name in ["P_2", "recall_2", "ndcg_cut_3", "recip_rank", "success_1"]:
        plain = rv.metric_value(name, rv.grades(rv.rank_docs(scores), qrels_q), [0, 2, 1, 3])
        assert rv.tie_aware(name, scores, qrels_q) == pytest.approx(plain)


# --------------------------------------------------------------------- comparison


def test_compare_identical_runs():
    per = {f"q{i}": i / 10 for i in range(10)}
    c = rv.compare(per, dict(per), n_boot=500, n_perm=500)
    assert c.delta == 0.0 and c.p_value == 1.0 and c.ties == 10 and not c.significant


def test_compare_detects_consistent_improvement_and_is_seeded():
    rng = random.Random(3)
    a = {f"q{i}": rng.random() * 0.5 for i in range(80)}
    b = {q: v + 0.05 + rng.gauss(0, 0.03) for q, v in a.items()}
    c1 = rv.compare(a, b, n_boot=2000, n_perm=2000, seed=1)
    c2 = rv.compare(a, b, n_boot=2000, n_perm=2000, seed=1)
    assert c1 == c2
    assert c1.significant and c1.ci_low > 0 and c1.p_value < 0.01
    assert c1.delta == pytest.approx(statistics.fmean(b[q] - a[q] for q in a))


def test_paired_ci_is_tighter_than_unpaired_for_correlated_queries():
    rng = random.Random(5)
    a = {f"q{i}": rng.random() for i in range(100)}  # large per-query variance
    b = {q: v + 0.03 + rng.gauss(0, 0.02) for q, v in a.items()}
    c = rv.compare(a, b, n_boot=2000, n_perm=200)
    lo, hi = rv.unpaired_ci(list(a.values()), list(b.values()), n_boot=2000)
    assert c.ci_low > 0 and lo < 0
    assert (c.ci_high - c.ci_low) < (hi - lo) / 5


def test_compare_requires_same_queries():
    with pytest.raises(ValueError, match="different queries"):
        rv.compare({"q1": 1.0}, {"q2": 1.0})
    with pytest.raises(ValueError, match="no queries"):
        rv.compare({}, {})


# ----------------------------------------------------------------- simulation / CLI


def test_simulation_is_deterministic_and_well_formed():
    b1, b2 = rv.simulate(20, seed=1), rv.simulate(20, seed=1)
    assert b1.qrels == b2.qrels and b1.chunks == b2.chunks
    for q, rel in b1.qrels.items():
        assert 1 <= sum(1 for g in rel.values() if g > 0) <= 6
        for s in ("A", "B", "L"):
            assert len(b1.chunks[s][q]) == 20


def test_missing_policy_changes_the_winner_on_the_bench():
    bench = rv.simulate(200, seed=11)
    docrun = {s: rv.collapse_run(r) for s, r in bench.chunks.items()}
    hard = sorted(
        bench.qrels,
        key=lambda q: rv.evaluate({q: bench.qrels[q]}, docrun["B"], ["ndcg_cut_10"]).means[
            "ndcg_cut_10"
        ],
    )
    flaky = {q: s for q, s in docrun["B"].items() if q not in set(hard[:40])}  # hardest fail
    skip = rv.evaluate(bench.qrels, flaky, ["ndcg_cut_10"], missing="skip").means["ndcg_cut_10"]
    zero = rv.evaluate(bench.qrels, flaky, ["ndcg_cut_10"], missing="zero").means["ndcg_cut_10"]
    full = rv.evaluate(bench.qrels, docrun["B"], ["ndcg_cut_10"]).means["ndcg_cut_10"]
    assert skip > full  # dropping failed queries flatters the system
    assert zero <= full


def test_cli_eval_compare_ties(tmp_path, capsys):
    out = rv.run_demo(60, seed=3, write_dir=str(tmp_path))
    assert "[6]" in out and (tmp_path / "run_B.txt").exists()
    q, a = str(tmp_path / "qrels.txt"), str(tmp_path / "run_A.txt")
    assert rv.main(["eval", "--qrels", q, "--run", a, "-m", "ndcg_cut_10,recall_10"]) == 0
    text = capsys.readouterr().out
    assert "queries evaluated: 60" in text and "ndcg_cut_10" in text
    chunks = str(tmp_path / "run_A_chunks.txt")
    # chunk ids never match document qrels: every metric is silently 0 -> warn
    rv.main(["eval", "--qrels", q, "--run", chunks, "-m", "ndcg_cut_10"])
    text = capsys.readouterr().out
    assert "coverage: 0.0%" in text and "--chunk-sep" in text and "0.0000" in text
    assert rv.main(["eval", "--qrels", q, "--run", chunks, "--chunk-sep", "#"]) == 0
    text = capsys.readouterr().out
    assert "queries evaluated: 60" in text and "warning: no retrieved" not in text
    b = str(tmp_path / "run_B.txt")
    rv.main(["compare", "--qrels", q, "--run-a", a, "--run-b", b, "--missing", "skip"])
    text = capsys.readouterr().out
    assert "warning: comparing on" in text and "verdict:" in text
    assert rv.main(["ties", "--qrels", q, "--run", str(tmp_path / "run_rrf.txt")]) == 0
    assert "pessimistic" in capsys.readouterr().out


# -------------------------------------------- optional parity with the real trec_eval


def test_parity_with_pytrec_eval_on_random_runs():
    # trec_eval's C code via pytrec_eval; mandatory in CI so the check can't silently skip
    if os.environ.get("CI"):
        import pytrec_eval
    else:
        pytrec_eval = pytest.importorskip("pytrec_eval")
    rng = random.Random(42)
    qrels, run = {}, {}
    for i in range(60):
        q = f"q{i}"
        docs = [f"d{j:02d}" for j in range(30)]
        qrels[q] = {d: rng.choice([0, 0, 0, 1, 2, 3]) for d in docs if rng.random() < 0.5}
        if i % 10 != 0:  # some judged queries are missing from the run
            run[q] = {d: float(rng.randint(0, 6)) for d in rng.sample(docs, rng.randint(1, 25))}
    run["orphan"] = {"x": 1.0}
    metrics = ["P_5", "recall_10", "success_1", "ndcg_cut_10", "map_cut_10", "map"]
    metrics += ["recip_rank", "Rprec", "ndcg"]

    def measure(m):  # "ndcg_cut_10" -> "ndcg_cut.10"
        head, _, tail = m.rpartition("_")
        return f"{head}.{tail}" if tail.isdigit() else m

    ref = pytrec_eval.RelevanceEvaluator(qrels, {measure(m) for m in metrics}).evaluate(run)
    ours = rv.evaluate(qrels, run, metrics, missing="skip")
    assert set(ref) == set(ours.per_query)
    for q in ref:
        for m in metrics:
            assert ours.per_query[q][m] == pytest.approx(ref[q][m], abs=1e-9), (q, m)
