import math
import random
import urllib.error
import urllib.request
from threading import Thread

import pytest
from drift import (
    CONTENT_TYPE,
    DriftMonitor,
    bin_counts,
    classify,
    kolmogorov_q,
    ks_2samp,
    ks_statistic,
    main,
    make_server,
    psi,
    psi_categorical,
    psi_from_counts,
    psi_null_mean,
    quantile_edges,
    render_prometheus,
)


@pytest.fixture
def rng():
    return random.Random(42)


# ---------------------------------------------------------------------- PSI


def test_quantile_edges_give_equal_mass_bins(rng):
    ref = [rng.random() for _ in range(10_000)]
    edges = quantile_edges(ref, 10)
    assert len(edges) == 9
    counts = bin_counts(ref, edges)
    assert all(abs(c - 1000) <= 2 for c in counts)


def test_edges_deduplicate_ties():
    ref = [0] * 80 + list(range(1, 21))  # 80% zeros -> most deciles collapse to 0
    edges = quantile_edges(ref, 10)
    assert edges == sorted(set(edges))
    assert len(edges) < 9


def test_out_of_range_values_land_in_outer_bins():
    edges = [1.0, 2.0, 3.0]
    assert bin_counts([-1e9, 1.0, 1.5, 3.0, 1e9], edges) == [2, 1, 1, 1]


def test_psi_is_zero_for_identical_and_symmetric():
    assert psi_from_counts([10, 20, 30], [1, 2, 3]) == pytest.approx(0)
    a, b = [50, 30, 20], [20, 30, 50]
    assert psi_from_counts(a, b) == pytest.approx(psi_from_counts(b, a))


def test_psi_hand_computed():
    # p = (.5, .5), q = (.8, .2)
    expected = (0.8 - 0.5) * math.log(0.8 / 0.5) + (0.2 - 0.5) * math.log(0.2 / 0.5)
    assert psi_from_counts([50, 50], [80, 20]) == pytest.approx(expected)


def test_psi_empty_bin_is_finite():
    assert math.isfinite(psi_from_counts([50, 50, 0], [0, 50, 50]))


def test_psi_tracks_symmetric_kl_for_mean_shift(rng):
    # For N(δ,1) vs N(0,1) the continuous symmetric KL is δ²; decile binning loses a little.
    ref = [rng.gauss(0, 1) for _ in range(50_000)]
    cur = [rng.gauss(0.5, 1) for _ in range(50_000)]
    value = psi(ref, cur)
    assert 0.20 < value < 0.27  # binned ≈ 0.24, plus sampling noise


def test_psi_null_mean_matches_simulation(rng):
    ref = [rng.gauss(0, 1) for _ in range(10_000)]
    edges = quantile_edges(ref, 10)
    rc = bin_counts(ref, edges)
    n = 500
    sims = [psi_from_counts(rc, bin_counts([rng.gauss(0, 1) for _ in range(n)], edges))
            for _ in range(200)]  # fmt: skip
    theory = psi_null_mean(10, len(ref), n)
    assert sum(sims) / len(sims) == pytest.approx(theory, rel=0.2)


def test_psi_categorical_new_category_is_penalised():
    ref = ["us"] * 50 + ["eu"] * 50
    assert psi_categorical(ref, ref) == pytest.approx(0)
    shifted = ["us"] * 45 + ["eu"] * 45 + ["ap"] * 10
    # 10% of traffic in a category never seen in training is a real incident
    assert classify(psi_categorical(ref, shifted)) == "drift"


def test_classify_thresholds():
    assert classify(0.05) == "ok"
    assert classify(0.10) == "warn"
    assert classify(0.25) == "drift"


# ----------------------------------------------------------------------- KS


def test_ks_statistic_hand_computed():
    # ECDFs of {1,2,3} and {2,3,4}: max gap 1/3
    assert ks_statistic([1, 2, 3], [2, 3, 4]) == pytest.approx(1 / 3)
    assert ks_statistic([1, 2], [3, 4]) == 1.0
    assert ks_statistic([1, 2, 3], [1, 2, 3]) == 0.0


def test_ks_ties_are_handled():
    # naive merge without tie handling reports 0.5 here; the true sup gap is 0
    assert ks_statistic([0, 0, 1, 1], [0, 1]) == 0.0


def test_kolmogorov_q_known_values():
    # Q(λ) reference values of the Kolmogorov distribution
    assert kolmogorov_q(0.0) == 1.0
    assert kolmogorov_q(1.3581) == pytest.approx(0.05, abs=1e-4)
    assert kolmogorov_q(1.6276) == pytest.approx(0.01, abs=1e-4)
    assert kolmogorov_q(5.0) < 1e-20


def test_ks_detects_shift_and_accepts_null(rng):
    a = [rng.gauss(0, 1) for _ in range(2000)]
    same = [rng.gauss(0, 1) for _ in range(2000)]
    moved = [rng.gauss(0.3, 1) for _ in range(2000)]
    assert ks_2samp(a, same)[1] > 0.01
    assert ks_2samp(a, moved)[1] < 1e-6


def test_ks_false_positive_rate_is_near_alpha(rng):
    ref = [rng.gauss(0, 1) for _ in range(5000)]
    hits = sum(ks_2samp(ref, [rng.gauss(0, 1) for _ in range(300)])[1] < 0.05 for _ in range(300))
    assert 0.01 < hits / 300 < 0.10


# ------------------------------------------------------------------ monitor


def _reference(rng, n=5000):
    return {
        "x": [rng.gauss(0, 1) for _ in range(n)],
        "region": [rng.choice(["us", "eu"]) for _ in range(n)],
    }


def test_monitor_reports_insufficient_data_until_min_samples(rng):
    mon = DriftMonitor(_reference(rng), window=1000, min_samples=200)
    for _ in range(199):
        mon.observe({"x": rng.gauss(0, 1), "region": "us"})
    res = {r.feature: r for r in mon.evaluate()}
    assert res["x"].status == "insufficient_data"
    assert math.isnan(res["x"].psi)


def test_monitor_flags_numeric_and_categorical_drift(rng):
    mon = DriftMonitor(_reference(rng), window=2000, min_samples=500)
    for _ in range(2000):
        mon.observe({"x": rng.gauss(0, 1), "region": rng.choice(["us", "eu"])})
    assert all(r.status == "ok" for r in mon.evaluate())
    for _ in range(2000):  # window fully replaced by drifted traffic
        mon.observe({"x": rng.gauss(1.0, 1), "region": "eu"})
    res = {r.feature: r for r in mon.evaluate()}
    assert res["x"].status == "drift" and res["x"].ks_p < 1e-6
    assert res["region"].status == "drift"
    assert res["region"].kind == "categorical" and math.isnan(res["region"].ks_p)


def test_monitor_tracks_nulls_separately(rng):
    mon = DriftMonitor(_reference(rng), window=1000, min_samples=100)
    for i in range(1000):
        mon.observe({"x": None if i % 4 == 0 else rng.gauss(0, 1), "region": "us"})
    x = next(r for r in mon.evaluate() if r.feature == "x")
    assert x.null_fraction == pytest.approx(0.25)
    assert x.n_current == 750
    assert x.status == "ok"  # nulls do not distort the distribution test


def test_monitor_rejects_bad_config(rng):
    with pytest.raises(ValueError):
        DriftMonitor(_reference(rng), window=100, min_samples=500)
    with pytest.raises(ValueError):
        DriftMonitor({"empty": [None, None]})


# --------------------------------------------------------------- prometheus


def test_render_prometheus_format(rng):
    mon = DriftMonitor({'we"ird\\name': [rng.gauss(0, 1) for _ in range(1000)],
                        "cat": ["a", "b"] * 500}, window=500, min_samples=100)  # fmt: skip
    for _ in range(500):
        mon.observe({'we"ird\\name': rng.gauss(0, 1), "cat": "a"})
    text = render_prometheus(mon.evaluate(), evaluations=3)
    assert text.endswith("\n")
    assert "# TYPE drift_psi gauge" in text
    assert 'drift_psi{feature="we\\"ird\\\\name"}' in text
    assert 'drift_ks_pvalue{feature="cat"}' not in text  # KS only for numeric
    assert 'drift_severity{feature="cat"} 2' in text
    assert "drift_evaluations_total 3" in text
    for line in text.splitlines():
        if not line.startswith("#"):
            name_labels, value = line.rsplit(" ", 1)
            float(value)  # every sample value parses (NaN included)


def test_metrics_endpoint_serves_exposition_format(rng):
    mon = DriftMonitor({"x": [rng.gauss(0, 1) for _ in range(1000)]}, window=500, min_samples=100)
    for _ in range(500):
        mon.observe({"x": rng.gauss(0, 1)})
    srv = make_server(mon, "127.0.0.1", 0)
    Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        with urllib.request.urlopen(url + "/metrics", timeout=5) as resp:
            assert resp.headers["Content-Type"] == CONTENT_TYPE
            body = resp.read().decode()
        assert 'drift_severity{feature="x"} 0' in body
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(url + "/nope", timeout=5)
        assert err.value.code == 404
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------- CLI


def test_compare_cli_exit_code_is_worst_severity(tmp_path, rng, capsys):
    ref, same, cur = tmp_path / "ref.csv", tmp_path / "same.csv", tmp_path / "cur.csv"
    ref.write_text("x,plan\n" + "".join(f"{rng.gauss(0, 1)},{rng.choice('ab')}\n"
                                        for _ in range(3000)))  # fmt: skip
    same.write_text("x,plan\n" + "".join(f"{rng.gauss(0, 1)},{rng.choice('ab')}\n"
                                         for _ in range(3000)))  # fmt: skip
    cur.write_text("x,plan\n" + "".join(f"{rng.gauss(0.8, 1)},{rng.choice('ab')}\n"
                                        for _ in range(3000)) + ",a\n")  # fmt: skip
    assert main(["compare", str(ref), str(same)]) == 0
    assert main(["compare", str(ref), str(cur)]) == 2
    out = capsys.readouterr().out
    assert "categorical" in out and "drift" in out
