import math
import random
import statistics

import pytest
from canary import (
    CanaryRollout,
    Guard,
    RolloutConfig,
    ShadowReport,
    ShadowSampler,
    StickyRouter,
    binomial,
    bucket,
    event_probs,
    events_to_canary_requests,
    fixed_horizon_events,
    main,
    peeking_experiment,
    simulate_rollout,
    two_prop_z,
    wald_asn,
    wald_bounds,
    wilson,
)

KEYS = [f"user-{i}" for i in range(20_000)]


# ---------------------------------------------------------------- routing


def test_bucket_is_deterministic_and_in_range():
    assert bucket("u1", "s") == bucket("u1", "s")
    assert bucket("u1", "s") != bucket("u1", "t")
    assert all(0.0 <= bucket(k, "s") < 1.0 for k in KEYS[:1000])


def test_bucket_is_roughly_uniform():
    deciles = [0] * 10
    for k in KEYS:
        deciles[int(bucket(k, "salt") * 10)] += 1
    # 2000 expected per decile, sd ~42; 6 sd tolerance
    assert all(abs(c - 2000) < 260 for c in deciles)


def test_router_weight_extremes_and_validation():
    r = StickyRouter("s", 0.0)
    assert all(r.route(k) == "baseline" for k in KEYS[:500])
    r.set_weight(1.0)
    assert all(r.route(k) == "canary" for k in KEYS[:500])
    with pytest.raises(ValueError):
        r.set_weight(1.5)
    with pytest.raises(ValueError):
        StickyRouter("s", -0.1)


def test_router_is_monotone_in_weight():
    r = StickyRouter("exp-1")
    prev: set[str] = set()
    for w in (0.01, 0.05, 0.25, 0.5, 0.9):
        r.set_weight(w)
        on = {k for k in KEYS if r.route(k) == "canary"}
        assert prev <= on, "a user moved from canary back to baseline as weight grew"
        assert abs(len(on) / len(KEYS) - w) < 0.02
        prev = on


def test_new_salt_gives_independent_cohort():
    a, b = StickyRouter("exp-1", 0.2), StickyRouter("exp-2", 0.2)
    both = sum(a.route(k) == b.route(k) == "canary" for k in KEYS)
    expected = 0.04 * len(KEYS)  # 800, sd ~28
    assert abs(both - expected) < 150


def test_shadow_skips_side_effects_and_caps_fraction():
    sh = ShadowSampler(0.1, "shadow")
    assert not sh.should_mirror("anything", idempotent=False)
    assert sh.skipped_side_effects == 1
    mirrored = sum(sh.should_mirror(k) for k in KEYS)
    assert abs(mirrored / len(KEYS) - 0.1) < 0.01
    assert sh.mirrored == mirrored
    with pytest.raises(ValueError):
        ShadowSampler(1.2, "x")


def test_shadow_sample_is_sticky():
    sh = ShadowSampler(0.3, "shadow")
    first = [sh.should_mirror(k) for k in KEYS[:2000]]
    assert first == [sh.should_mirror(k) for k in KEYS[:2000]]


def test_shadow_report_agreement_and_failures():
    rep = ShadowReport()
    assert rep.record("Paris", "  paris ")
    assert not rep.record("Paris", "Lyon")
    assert not rep.record("Paris", None)
    assert (rep.n, rep.agree, rep.candidate_errors) == (3, 1, 1)
    p, lo, hi = rep.agreement()
    assert p == pytest.approx(1 / 3)
    assert lo < p < hi


def test_wilson_known_values_and_edges():
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4)
    assert hi == pytest.approx(0.5962, abs=1e-4)
    assert wilson(0, 10)[0] == 0.0
    assert wilson(10, 10)[1] == 1.0
    assert wilson(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        wilson(11, 10)


# ---------------------------------------------------------------- SPRT maths


def test_event_probs():
    p0, p1 = event_probs(0.1, 2.0)
    assert p0 == 0.1
    assert p1 == pytest.approx(0.2 / 1.1)
    # at 50/50 with ratio 3, a bad event is the canary's 3 times out of 4
    assert event_probs(0.5, 3.0)[1] == pytest.approx(0.75)
    for bad in ((0.0, 2.0), (1.0, 2.0), (0.5, 1.0)):
        with pytest.raises(ValueError):
            event_probs(*bad)


def test_wald_bounds():
    upper, lower = wald_bounds(0.05, 0.2)
    assert upper == pytest.approx(math.log(16))
    assert lower == pytest.approx(math.log(0.2 / 0.95))
    with pytest.raises(ValueError):
        wald_bounds(0.6, 0.5)


def test_guard_crosses_upper_on_canary_events_and_freezes():
    g = Guard("error", ratio=2.0, alpha=0.05, beta=0.2)
    step = math.log(event_probs(0.1, 2.0)[1] / 0.1)
    need = math.ceil(g.upper / step)
    for i in range(need):
        assert not g.failed
        g.observe(True, 0.1)
        assert g.failed == (i == need - 1)
    llr = g.llr
    g.observe(False, 0.1)  # frozen once failed
    assert g.llr == llr and g.baseline_events == 0
    assert not g.passing


def test_guard_passes_on_baseline_events():
    g = Guard("error")
    while not g.passing:
        g.observe(False, 0.1)
        assert g.baseline_events < 1000
    assert not g.failed


def test_guard_llr_is_share_aware():
    # the same canary event is stronger evidence when the canary has less traffic
    lo, hi = Guard("a"), Guard("b")
    lo.observe(True, 0.01)
    hi.observe(True, 0.5)
    assert lo.llr > hi.llr > 0


def test_wald_asn_matches_simulation():
    rng = random.Random(3)
    for under_h1 in (False, True):
        p0, p1 = event_probs(0.1, 2.0)
        p = p1 if under_h1 else p0
        lengths, fails = [], 0
        for _ in range(3000):
            g = Guard("x", 2.0, 0.05, 0.2)
            n = 0
            while not (g.failed or g.passing):
                g.observe(rng.random() < p, 0.1)
                n += 1
            lengths.append(n)
            fails += g.failed
        wald = wald_asn(0.1, 2.0, 0.05, 0.2, under_h1)
        mean = statistics.fmean(lengths)
        # Wald ignores overshoot, so the simulation runs a little longer, never shorter
        assert wald * 0.95 < mean < wald * 1.3
        rate = fails / 3000
        if under_h1:
            assert 0.74 < rate < 0.87  # power ~ 1 - beta
        else:
            assert rate < 0.07  # alpha 0.05, Wald bound ~ alpha / (1 - beta)


def test_sprt_needs_fewer_events_than_fixed_horizon():
    fh = fixed_horizon_events(0.1, 2.0, 0.05, 0.2)
    assert 95 < fh < 105
    assert wald_asn(0.1, 2.0, 0.05, 0.2, False) < 0.6 * fh
    assert wald_asn(0.1, 2.0, 0.05, 0.2, True) < 0.7 * fh


def test_events_to_canary_requests():
    # 100 events at 10% share, 1% rate both arms -> 10,000 total requests, 1,000 canary
    assert events_to_canary_requests(100, 0.1, 0.01, 0.01) == pytest.approx(1000)


def test_two_prop_z():
    assert two_prop_z(0, 0, 5, 100) == 0.0
    assert two_prop_z(0, 100, 0, 100) == 0.0
    assert two_prop_z(20, 1000, 10, 1000) > 1.645
    assert two_prop_z(10, 1000, 20, 1000) < 0


# ---------------------------------------------------------------- simulation helpers


def test_binomial_moments_and_edges():
    rng = random.Random(1)
    assert binomial(rng, 0, 0.5) == 0
    assert binomial(rng, 10, 0.0) == 0
    assert binomial(rng, 10, 1.0) == 10
    for n, p in ((1000, 0.01), (200, 0.3), (50, 0.9)):
        xs = [binomial(rng, n, p) for _ in range(20_000)]
        assert all(0 <= x <= n for x in xs)
        assert statistics.fmean(xs) == pytest.approx(n * p, rel=0.03)
        assert statistics.pvariance(xs) == pytest.approx(n * p * (1 - p), rel=0.08)


def test_peeking_inflates_false_rollbacks_but_sprt_does_not():
    res = peeking_experiment(400, random.Random(5), looks=60, per_look=1000)
    naive = res.naive_peeking_rejects / res.trials
    sprt = res.sprt_rejects / res.trials
    assert naive > 0.2  # ~1 in 3 healthy canaries rolled back
    assert sprt < 0.09
    assert naive > 3 * sprt


def test_peeking_experiment_detects_real_regression():
    res = peeking_experiment(100, random.Random(6), rate_c=0.03, looks=30)
    assert res.sprt_rejects == 100
    assert res.sprt_mean_canary_requests_at_reject is not None
    assert res.sprt_mean_canary_requests_at_reject < 1500


# ---------------------------------------------------------------- rollout controller


def test_config_validation_and_alpha_split():
    cfg = RolloutConfig()
    assert cfg.alpha_per_test == pytest.approx(0.05 / 8)
    for bad in (
        dict(steps=()),
        dict(steps=(0.5, 0.25)),
        dict(steps=(0.1, 1.0)),
        dict(steps=(0.1, 0.1)),
        dict(min_canary_requests=10, max_canary_requests=5),
    ):
        with pytest.raises(ValueError):
            RolloutConfig(**bad)


def test_rollout_advances_through_steps_with_no_bad_events():
    cfg = RolloutConfig(steps=(0.05, 0.5), min_canary_requests=10, max_canary_requests=100)
    ro = CanaryRollout(cfg)
    assert ro.weight == 0.05
    # no events at all: the SPRT never moves, truncation passes on LLR == 0
    ro.record_batch(99, 1881, [])
    assert ro.status == "running"
    ro.record_batch(1, 19, [])
    assert ro.weight == 0.5 and ro.history[-1].reason.startswith("truncated")
    ro.record_batch(100, 100, [])
    assert ro.status == "promoted" and ro.weight == 1.0
    assert [h.decision for h in ro.history] == ["pass", "pass"]
    assert ro.record("canary") == "promoted"  # closed rollouts ignore traffic


def test_rollout_rolls_back_on_canary_errors_immediately():
    ro = CanaryRollout(RolloutConfig(steps=(0.1, 0.5)))
    status = "running"
    sent = 0
    while status == "running":
        ro.record("baseline")
        ro.record("baseline")
        status = ro.record("canary", ["error"])
        sent += 1
    assert status == "rolled_back" and ro.weight == 0.0
    assert sent < 20
    h = ro.history[-1]
    assert h.decision == "rollback" and h.reason.startswith("error")
    assert h.events["error"][0] == sent


def test_rollout_pass_waits_for_dwell():
    cfg = RolloutConfig(steps=(0.1, 0.5), min_canary_requests=300)
    ro = CanaryRollout(cfg)
    # 200 baseline errors, no canary errors: guard is passing long before the dwell
    ro.record_batch(10, 90, [("error", False)] * 200 + [("slo_violation", False)] * 200)
    assert all(g.passing for g in ro.guards.values())
    assert ro.status == "running" and ro.step == 0
    ro.record_batch(290, 2610, [])
    assert ro.step == 1 and ro.history[0].reason == "all guards at SPRT lower bound"


def test_rollout_truncation_fails_closed_when_leaning_to_harm():
    cfg = RolloutConfig(steps=(0.5,), min_canary_requests=10, max_canary_requests=50)
    ro = CanaryRollout(cfg)
    ro.record_batch(50, 50, [("error", True)])  # one canary event: LLR > 0, no crossing
    assert ro.status == "rolled_back"
    assert "truncated with LLR > 0" in ro.history[-1].reason


def test_rollout_rejects_bad_input():
    ro = CanaryRollout()
    with pytest.raises(ValueError):
        ro.record("prod")
    with pytest.raises(KeyError):
        ro.record("canary", ["oom"])


def test_simulated_rollout_outcomes():
    rng = random.Random(9)
    base = {"error": 0.01, "slo_violation": 0.02}
    healthy = [simulate_rollout(RolloutConfig(), base, base, rng) for _ in range(60)]
    assert sum(r.status == "promoted" for r in healthy) >= 54
    assert all(r.excess_bad_requests == 0 for r in healthy)
    bad = {"error": 0.03, "slo_violation": 0.02}
    broken = [simulate_rollout(RolloutConfig(), bad, base, rng) for _ in range(60)]
    assert all(r.status == "rolled_back" for r in broken)
    assert statistics.median(r.steps_passed for r in broken) == 0


def test_progressive_rollout_limits_blast_radius_vs_single_step():
    rng = random.Random(10)
    base = {"error": 0.01, "slo_violation": 0.02}
    bad = {"error": 0.03, "slo_violation": 0.02}
    prog = [simulate_rollout(RolloutConfig(), bad, base, rng) for _ in range(150)]
    single = [simulate_rollout(RolloutConfig(steps=(0.5,)), bad, base, rng) for _ in range(150)]
    p = statistics.median(r.excess_bad_requests for r in prog)
    s = statistics.median(r.excess_bad_requests for r in single)
    assert p < 0.8 * s
    # ...but it takes far longer in wall-clock traffic to reach a decision
    assert statistics.median(r.total_requests for r in prog) > 10 * statistics.median(
        r.total_requests for r in single
    )


def test_cli_smoke(capsys):
    main(["route", "--users", "2000"])
    assert "moved canary -> baseline while the weight increased: 0" in capsys.readouterr().out
    main(["power", "--trials", "200"])
    assert "Wald approx" in capsys.readouterr().out
    main(["peeking", "--trials", "20", "--looks", "10"])
    assert "SPRT checked at every event" in capsys.readouterr().out
    main(["rollout", "--trials", "5"])
    assert "example progressive run" in capsys.readouterr().out
