import math
import random
import sys
from bisect import bisect_right
from functools import cache
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fs_sim import (  # noqa: E402
    D,
    H,
    SimConfig,
    _solve,
    auc,
    fit_logreg,
    generate,
    main,
    predict,
    run,
)

SMALL = SimConfig(users=120, days=8, train_days=5, ato_fraction=0.12, seed=3)


@cache
def default_run():
    return run(SimConfig())


# ---------------------------------------------------------------- AUC / model


def auc_pairs(scores, labels):
    pos = [s for s, y in zip(scores, labels, strict=True) if y]
    neg = [s for s, y in zip(scores, labels, strict=True) if not y]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


@pytest.mark.parametrize("seed", range(10))
def test_auc_matches_pairwise_definition_with_ties(seed):
    rng = random.Random(seed)
    labels = [rng.random() < 0.3 for _ in range(60)]
    labels[0], labels[1] = True, False
    scores = [rng.choice([0, 1, 2, 3]) + (rng.random() if seed % 2 else 0) for _ in labels]
    assert auc(scores, labels) == pytest.approx(auc_pairs(scores, labels))


def test_auc_extremes_and_single_class():
    assert auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert auc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0
    assert auc([5, 5, 5, 5], [0, 1, 0, 1]) == 0.5
    with pytest.raises(ValueError):
        auc([1, 2], [1, 1])


def test_solve():
    a = [[0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [3.0, 0.0, 1.0]]  # needs pivoting
    x = [1.5, -2.0, 0.25]
    b = [sum(a[i][j] * x[j] for j in range(3)) for i in range(3)]
    assert _solve(a, b) == pytest.approx(x)


def test_logreg_recovers_weights_and_zeroes_gradient():
    rng = random.Random(0)
    true = [-1.0, 2.0, -0.5]
    x, y = [], []
    for _ in range(4000):
        xi = [1.0, rng.gauss(0, 1), rng.gauss(0, 1)]
        p = 1 / (1 + math.exp(-sum(a * b for a, b in zip(true, xi, strict=True))))
        x.append(xi)
        y.append(int(rng.random() < p))
    w = fit_logreg(x, y, l2=0.0)
    assert w == pytest.approx(true, abs=0.15)
    z = predict(w, x)
    grad = [
        sum((1 / (1 + math.exp(-zi)) - yi) * xi[k] for zi, yi, xi in zip(z, y, x, strict=True))
        for k in range(3)
    ]
    assert max(abs(g) for g in grad) < 1e-6


# ---------------------------------------------------------------- scenario generator


def test_generate_is_deterministic():
    a, b = generate(SMALL), generate(SMALL)
    assert a.queries == b.queries and a.labels == b.labels
    assert a.views["txn_1h"].rows == b.views["txn_1h"].rows


def test_stream_rows_count_trailing_hour_including_self():
    ds = generate(SMALL)
    ts_by_user = {}
    for q in ds.queries:
        ts_by_user.setdefault(q.entity, []).append(q.ts)
    for r in ds.views["txn_1h"].rows[:2000]:
        ts = ts_by_user[r.entity]
        expect = bisect_right(ts, r.event_ts) - bisect_right(ts, r.event_ts - H)
        assert r.values["txn_1h"] == expect >= 1
        assert r.created_ts > r.event_ts


def test_batch_rows_stamped_at_window_end_and_written_after():
    ds = generate(SMALL)
    rows = ds.views["txn_1d"].rows
    assert len(rows) == SMALL.users * SMALL.days
    total = sum(r.values["txn_1d"] for r in rows)
    assert total == len(ds.queries)  # every transaction lands in exactly one day
    for r in rows:
        assert r.event_ts % D == 0
        assert 2 * H <= r.created_ts - r.event_ts <= 10 * H


def test_chargebacks_are_backdated_to_fraud_transactions():
    ds = generate(SMALL)
    fraud = {(q.entity, q.ts) for q, y in zip(ds.queries, ds.labels, strict=True) if y}
    rows = ds.views["chargebacks"].rows
    assert rows
    for r in rows:
        assert (r.entity, r.event_ts) in fraud
        assert 3 * D <= r.created_ts - r.event_ts <= 30 * D
        assert r.values["chargebacks"] >= 1


# ---------------------------------------------------------------- experiment results


def test_delivery_log_join_is_exactly_what_was_served():
    out = run(SMALL)
    r = out["results"]["delivery log"]
    assert all(s.mismatch_rate == 0 for s in r["skew"].values())
    assert r["auc_offline"] == r["auc_served"]


def test_event_join_misses_the_stream_row_on_every_request():
    out = run(SMALL)
    s = out["results"]["event (Feast default)"]["skew"]["txn_1h"]
    # each request's own stream row has event_ts == t but is written later
    assert s.mismatch_rate == 1.0 and s.online_only == 0
    strict = out["results"]["event, strict <"]["skew"]["txn_1h"]
    assert strict.mismatch_rate < 0.05


def test_created_join_matches_push_views_but_not_hourly_batch():
    r = default_run()["results"]["created <= t"]["skew"]
    assert r["txn_1h"].mismatch_rate == 0 and r["chargebacks"].mismatch_rate == 0
    assert 0 < r["txn_1d"].mismatch_rate < 0.05
    assert r["txn_1d"].offline_newer == r["txn_1d"].n - r["txn_1d"].match - r["txn_1d"].offline_only


def test_strict_boundary_does_not_stop_backdated_chargeback_leak():
    r = default_run()["results"]
    assert r["event, strict <"]["skew"]["chargebacks"].offline_newer > 0
    assert r["created <= t"]["skew"]["chargebacks"].offline_newer == 0


def test_event_join_overstates_auc_honest_joins_do_not():
    r = default_run()["results"]
    ev = r["event (Feast default)"]
    assert ev["auc_offline"] - ev["auc_served"] > 0.02
    for j in ("created <= t", "delivery log"):
        assert abs(r[j]["auc_offline"] - r[j]["auc_served"]) < 0.005


@pytest.mark.parametrize(("lookback_h", "lost"), [(0, 13 * 400), (3, 400), (12, 0)])
def test_incremental_materialization_loses_daily_rows(lookback_h, lost):
    # 14 days of rows, the last is still pending at the last run; one day's job ran late
    ds = generate(SimConfig(), "event_window", lookback_h * H)
    assert ds.lost["txn_1d"] == lost
    assert generate(SimConfig(), "created_window").lost["txn_1d"] == 0


def test_cli(capsys):
    main(["--users", "80", "--seeds", "2"])
    out = capsys.readouterr().out
    assert out.startswith("2 seeds") and "delivery log" in out
    main(["--users", "80", "--materialize", "event_window"])
    out = capsys.readouterr().out
    assert "materialization=event_window" in out and "test AUC" in out
