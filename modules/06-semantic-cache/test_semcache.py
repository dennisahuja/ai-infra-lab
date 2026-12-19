import os
import subprocess
import sys
from pathlib import Path

import pytest
from semcache import (
    THRESHOLDS,
    Candidate,
    HashingEmbedder,
    OperatingPoint,
    Query,
    SemanticCache,
    best_threshold,
    cosine,
    dataset_queries,
    decide,
    entities,
    evaluate,
    guard_failures,
    load_dataset,
    main,
    namespace_key,
    negation_count,
    normalize,
    numbers,
    per_request_rates,
    required_precision,
    saving_per_request,
    simulate,
    sweep,
)

HERE = Path(__file__).parent


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


# ------------------------------------------------------------------- text


def test_normalize_folds_case_punctuation_space_and_contractions():
    assert normalize("  How do I   RESTART a Deployment?? ") == "how do i restart a deployment"
    assert normalize("Don’t cache this") == "do not cache this"
    assert normalize("I can't") == "i can not"
    assert normalize("ＨＩ") == "hi"  # full-width letters via NFKC


def test_numbers_are_a_canonical_multiset():
    assert numbers("scale to 5 replicas") == ("5",)
    assert numbers("5.0 km") == numbers("5 km")
    assert numbers("10 then 2") == numbers("2 then 10")
    assert numbers("10 and 10") != numbers("10")
    assert numbers("version 1.5") == ("1.5",)


def test_negation_count_includes_contractions():
    assert negation_count("pancakes without eggs") == 1
    assert negation_count("I don't want eggs") == 1
    assert negation_count("pancakes with eggs") == 0


def test_entities():
    assert entities("What is the capital of France?") == {"france"}
    assert entities("How much memory does an NVIDIA A100 have?") == {"a100"}  # acronym skipped
    assert entities("Delhi vs London time difference") == {"london"}  # sentence-initial skipped
    assert entities("what's the capital of france") == set()  # fails open
    assert entities("restart my k8s deployment") == {"kubernetes"}  # alias


# --------------------------------------------------------------- guards


@pytest.mark.parametrize(
    ("query", "candidate", "expected"),
    [
        ("Convert 42 km to miles", "Convert 10 km to miles", ["numbers"]),
        ("pancakes without eggs", "pancakes recipe", ["negation"]),
        ("What is the capital of Germany?", "What is the capital of France?", ["entity"]),
        (
            "How much memory does an NVIDIA L4 have?",
            "How much memory does an A100 have?",
            ["entity"],
        ),
        ("Which city is the capital of France?", "What is the capital of France?", []),
        ("list tables in Postgres", "How do I list all tables in PostgreSQL?", []),
        ("restart my k8s deployment", "How do I restart a Kubernetes deployment?", []),
        # one-sided extra entity is elaboration, not substitution
        ("restart a Kubernetes deployment on GKE", "restart a deployment", []),
    ],
)
def test_guard_failures(query, candidate, expected):
    assert guard_failures(query, candidate) == expected


# -------------------------------------------------------------- embedding


def test_embedding_is_unit_norm_and_deterministic():
    e = HashingEmbedder()
    v = e("How do I sort a Python dictionary by value?")
    assert abs(sum(x * x for x in v.values()) - 1.0) < 1e-9
    assert HashingEmbedder()("How do I sort a Python dictionary by value?") == v
    assert e("") == {}
    assert cosine(v, v) == pytest.approx(1.0)


def test_embedding_is_stable_across_processes():
    """Python's hash() is salted per process; a cache that survives a restart
    must not depend on it."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); from semcache import HashingEmbedder;"
        "v = HashingEmbedder()('restart kubernetes deployment');"
        "print(sorted(v.items())[:5])"
    )
    outs = set()
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        r = subprocess.run(
            [sys.executable, "-c", code, str(HERE)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outs.add(r.stdout)
    assert len(outs) == 1


def test_similarity_ordering():
    e = HashingEmbedder()
    base = e("How do I restart a Kubernetes deployment?")
    assert cosine(base, e("how to restart a deployment in kubernetes")) > 0.8
    one_typo = cosine(base, e("How do I restart a Kubernetes deploymnet?"))
    two_typos = cosine(base, e("How do I restrat a Kubernetes deploymnet?"))
    assert 0.6 < one_typo < 0.8  # documented: one typo already falls below t=0.8
    assert 0.2 < two_typos < one_typo
    assert cosine(base, e("Give me a simple recipe for pancakes")) < 0.1


# ------------------------------------------------------------------ cache


def test_namespace_key_separates_everything_but_the_prompt():
    k = namespace_key("llama-3.1-8b", "You are terse.", "acme", temperature=0, max_tokens=256)
    assert k == namespace_key(
        "llama-3.1-8b", "You are terse.", "acme", max_tokens=256, temperature=0
    )
    assert k != namespace_key(
        "llama-3.1-70b", "You are terse.", "acme", temperature=0, max_tokens=256
    )
    assert k != namespace_key(
        "llama-3.1-8b", "You are verbose.", "acme", temperature=0, max_tokens=256
    )
    assert k != namespace_key(
        "llama-3.1-8b", "You are terse.", "other", temperature=0, max_tokens=256
    )
    assert k != namespace_key(
        "llama-3.1-8b", "You are terse.", "acme", temperature=0, max_tokens=64
    )


def test_exact_tier_ignores_surface_noise():
    c = SemanticCache()
    c.store("How do I restart a Kubernetes deployment?", "kubectl rollout restart deploy/x")
    r = c.lookup("  how do i restart a kubernetes DEPLOYMENT ")
    assert r.kind == "exact" and r.score == 1.0
    assert c.stats.exact_hits == 1


def test_semantic_hit_and_namespace_isolation():
    c = SemanticCache(threshold=0.8)
    c.store("How do I restart a Kubernetes deployment?", "A", ns="tenant-a")
    r = c.lookup("how to restart a deployment in kubernetes", ns="tenant-a")
    assert r.kind == "semantic" and r.entry.response == "A" and r.score >= 0.8
    assert not c.lookup("how to restart a deployment in kubernetes", ns="tenant-b").hit


def test_guard_rejects_then_falls_through_to_next_candidate():
    c = SemanticCache(threshold=0.5)
    c.store("Convert 10 km to miles", "6.2 miles")
    c.store("Convert 42 km to miles", "26.1 miles")
    r = c.lookup("what is 42 km in miles?")
    assert r.hit and r.entry.response == "26.1 miles"
    assert any(p == "Convert 10 km to miles" for p, _, _ in r.rejected) or not r.rejected

    c2 = SemanticCache(threshold=0.5)
    c2.store("Convert 10 km to miles", "6.2 miles")
    r2 = c2.lookup("Convert 25 km to miles")
    assert not r2.hit and r2.rejected[0][2] == ["numbers"]
    assert c2.stats.guard_rejections == 1
    assert SemanticCache(threshold=0.5, guards=False).lookup("x").kind == "miss"


def test_guards_off_serves_the_wrong_answer():
    c = SemanticCache(threshold=0.5, guards=False)
    c.store("Convert 10 km to miles", "6.2 miles")
    assert c.lookup("Convert 25 km to miles").entry.response == "6.2 miles"


def test_sampled_responses_are_not_cached_by_default():
    c = SemanticCache()
    assert c.store("tell me a joke", "...", temperature=0.9) is None
    assert len(c) == 0 and c.stats.skipped_sampled == 1
    c2 = SemanticCache(cache_sampled=True)
    assert c2.store("tell me a joke", "...", temperature=0.9) is not None


def test_lru_eviction_respects_recency():
    c = SemanticCache(capacity=2, semantic=False)
    c.store("alpha question", "a")
    c.store("beta question", "b")
    assert c.lookup("alpha question").hit  # alpha is now most recent
    c.store("gamma question", "g")  # evicts beta
    assert len(c) == 2 and c.stats.evictions == 1
    assert c.lookup("alpha question").hit
    assert not c.lookup("beta question").hit


def test_ttl_expiry_on_both_tiers():
    clock = FakeClock()
    c = SemanticCache(ttl_s=60, clock=clock, threshold=0.8)
    c.store("How do I restart a Kubernetes deployment?", "A")
    clock.t = 59
    assert c.lookup("how to restart a deployment in kubernetes").kind == "semantic"
    clock.t = 60
    assert not c.lookup("how to restart a deployment in kubernetes").hit
    assert len(c) == 0 and c.stats.expirations == 1
    c.store("q", "r")
    clock.t = 200
    assert not c.lookup("q").hit


def test_store_same_prompt_replaces_entry():
    c = SemanticCache()
    c.store("What is the capital of France?", "old")
    c.store("what is the capital of france", "new")
    assert len(c) == 1
    assert c.lookup("What is the capital of France?").entry.response == "new"


def test_get_or_call_calls_model_once():
    calls = []

    def model(p: str) -> str:
        calls.append(p)
        return "answer"

    c = SemanticCache()
    out1, r1 = c.get_or_call("What is the capital of France?", model)
    out2, r2 = c.get_or_call("capital of France", model)
    assert out1 == out2 == "answer" and len(calls) == 1
    assert not r1.hit and r2.hit
    c.get_or_call("joke", model, temperature=1.0)
    c.get_or_call("joke", model, temperature=1.0)
    assert len(calls) == 3


def test_invalid_config():
    with pytest.raises(ValueError):
        SemanticCache(threshold=0)
    with pytest.raises(ValueError):
        SemanticCache(capacity=0)


# ------------------------------------------------------------- evaluation


def test_dataset_is_well_formed():
    ds = load_dataset()
    ids = [g["id"] for g in ds["groups"]]
    assert len(ids) == len(set(ids)) >= 20
    assert all(len(g["paraphrases"]) >= 3 for g in ds["groups"])
    canon = {normalize(g["canonical"]) for g in ds["groups"]}
    assert not canon & {normalize(p) for p in ds["novel"]}
    families: dict[str, int] = {}
    for g in ds["groups"]:
        families[g["family"]] = families.get(g["family"], 0) + 1
    assert sum(1 for n in families.values() if n >= 2) >= 10  # hard negatives exist


def test_decide_and_evaluate():
    cands = [Candidate("a", 0.9, False), Candidate("b", 0.85, True), Candidate("c", 0.5, True)]
    assert decide(cands, 0.8, guards=False).group == "a"
    assert decide(cands, 0.8, guards=True).group == "b"
    assert decide(cands, 0.88, guards=True) is None
    qs = [Query("x", "b"), Query("y", None)]
    p = evaluate(qs, [cands, cands], 0.8, guards=True)
    assert (p.correct, p.wrong, p.novel_hits) == (1, 0, 1)
    assert p.precision == 0.5 and p.recall == 1.0 and p.novel_hit_rate == 1.0


def test_sweep_regression_on_dataset():
    base, points = sweep()
    assert base.recall == 0.0  # no paraphrase is a normalised duplicate
    for guards in (False, True):
        recalls = [p.recall for p in points if p.guards is guards]
        assert recalls == sorted(recalls, reverse=True)  # recall falls with threshold
    by = {(p.threshold, p.guards): p for p in points}
    for t in THRESHOLDS:
        assert by[(t, True)].false_hits <= by[(t, False)].false_hits
    assert by[(0.3, False)].recall > 0.9
    assert by[(0.8, True)].precision > 0.9
    assert by[(0.65, True)].novel_hits < by[(0.65, False)].novel_hits  # guards earn their keep


def test_known_failure_direction_swap():
    """Documented limitation: order-insensitive features equate the two."""
    cached, _ = dataset_queries(load_dataset())
    c = SemanticCache(threshold=0.85)
    for gid, text in cached:
        c.store(text, gid)
    r = c.lookup("Convert 10 miles to km")
    assert r.hit and r.entry.response == "km-to-miles"


# -------------------------------------------------------------- economics


def test_saving_formula():
    assert saving_per_request(0.3, 0.0, 1.0, 10.0) == pytest.approx(0.3)
    assert saving_per_request(0.3, 0.01, 1.0, 10.0, 0.01) == pytest.approx(0.31 - 0.1 - 0.01)
    assert saving_per_request(0.0, 0.0, 1.0, 10.0, 0.01) == pytest.approx(-0.01)


def test_required_precision_matches_break_even():
    assert required_precision(1.0, 10.0) == pytest.approx(0.9)
    assert required_precision(1.0, 100.0) == pytest.approx(0.99)
    assert required_precision(1.0, 0.5) == 0.0  # a bad answer cheaper than a call
    for prec in (0.85, 0.95):
        # one served hit: positive iff prec exceeds the bound
        s = saving_per_request(prec, 1 - prec, 1.0, 10.0)
        assert (s > 0) == (prec > required_precision(1.0, 10.0))
    with pytest.raises(ValueError):
        required_precision(0.0, 1.0)


def test_per_request_rates():
    p = OperatingPoint(0.8, True, correct=30, wrong=3, novel_hits=2, positives=60, novels=20)
    pc, pf = per_request_rates(p, 0.4, 0.1)
    assert pc == pytest.approx(0.4 * 0.5)
    assert pf == pytest.approx(0.4 * 0.05 + 0.1 * 0.1)
    with pytest.raises(ValueError):
        per_request_rates(p, 0.8, 0.3)


def test_optimal_threshold_rises_with_false_hit_cost():
    _, points = sweep()
    ts = [best_threshold(points, r, 0.3, 0.1, 0.01)[0].threshold for r in (0, 1, 3, 10, 30, 100)]
    assert ts == sorted(ts)
    assert ts[-1] > ts[0]


# ------------------------------------------------------------- simulation


def test_simulation_tiers():
    res = {name: (st, fh) for name, st, fh in simulate(n_requests=1500, seed=3)}
    raw, norm = res["raw exact (string == string)"], res["normalised exact"]
    assert raw[1] == norm[1] == 0
    assert norm[0].hit_rate >= raw[0].hit_rate
    lo, hi = res["semantic t=0.6, no guards"], res["semantic t=0.8, guards"]
    assert lo[0].hit_rate >= hi[0].hit_rate >= norm[0].hit_rate
    assert lo[1] > hi[1]
    assert simulate(n_requests=300, seed=3)[2][1].semantic_hits == (
        simulate(n_requests=300, seed=3)[2][1].semantic_hits
    )


def test_cli(capsys):
    assert main(["query", "capital of France"]) == 0
    assert "capital-france" in capsys.readouterr().out
    assert main(["query", "What is the capital of Germany?", "--threshold", "0.4"]) == 1
    assert main(["sweep"]) == 0
    assert "normalised exact" in capsys.readouterr().out
    assert main(["economics"]) == 0
    assert main(["simulate", "--requests", "200"]) == 0
