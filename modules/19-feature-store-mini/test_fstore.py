import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fstore import (  # noqa: E402
    Delivery,
    FeatureRow,
    FeatureView,
    Query,
    delivery_clock,
    eligibility,
    main,
    materialize,
    pit_join,
    pit_join_bruteforce,
    push,
    serve,
    skew,
)

H = 3600


def row(e, ev, cr, v=None):
    return FeatureRow(e, ev, cr, {"v": v if v is not None else ev})


def random_view(rng, n_rows=60, entities=4, ttl=None, horizon=200):
    rows = []
    for _ in range(n_rows):
        ev = rng.randint(0, horizon)
        cr = ev + rng.choice([0, 0, rng.randint(0, 40), rng.randint(-5, 5)])
        rows.append(row(f"e{rng.randrange(entities)}", ev, cr, rng.random()))
    # duplicate event timestamps with different created timestamps (corrections)
    for r in rows[:8]:
        rows.append(row(r.entity, r.event_ts, r.created_ts + rng.randint(1, 30), rng.random()))
    return FeatureView("v", tuple(rows), ttl)


def random_queries(rng, n=80, entities=5, horizon=260):
    return [Query(f"e{rng.randrange(entities)}", rng.randint(-10, horizon)) for _ in range(n)]


# ---------------------------------------------------------------- join correctness


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("mode", ["event", "created"])
@pytest.mark.parametrize("inclusive", [True, False])
def test_sweep_matches_bruteforce(seed, mode, inclusive):
    rng = random.Random(seed)
    view = random_view(rng, ttl=rng.choice([None, 0, 15, 60]))
    qs = random_queries(rng)
    assert pit_join(qs, view, mode, inclusive=inclusive) == pit_join_bruteforce(
        qs, view, mode, inclusive=inclusive
    )


@pytest.mark.parametrize("seed", range(10))
def test_sweep_matches_bruteforce_custom_availability(seed):
    rng = random.Random(seed)
    view = random_view(rng, ttl=rng.choice([None, 30]))
    delay = {r: rng.choice([0, 7, 50, math.inf]) for r in view.rows}

    def avail(r):
        return r.created_ts + delay[r]

    qs = random_queries(rng)
    assert pit_join(qs, view, available=avail) == pit_join_bruteforce(qs, view, available=avail)


def test_result_aligned_with_query_order_not_time_order():
    view = FeatureView("v", (row("a", 10, 10), row("a", 20, 20), row("b", 5, 5)))
    qs = [Query("a", 25), Query("b", 6), Query("a", 15), Query("c", 99), Query("a", 1)]
    got = [r.event_ts if r else None for r in pit_join(qs, view)]
    assert got == [20, 5, 10, None, None]


def test_event_mode_returns_backfilled_future_value_created_mode_does_not():
    # value for event time 100 was only written at 500 (a backfill / correction)
    view = FeatureView("v", (row("a", 50, 50, 1), row("a", 100, 500, 2)))
    q = [Query("a", 200)]
    assert pit_join(q, view, "event")[0].values["v"] == 2  # leaks
    assert pit_join(q, view, "created")[0].values["v"] == 1  # what existed at t=200
    assert pit_join([Query("a", 500)], view, "created")[0].values["v"] == 2


def test_same_event_time_latest_created_wins_but_only_once_written():
    view = FeatureView("v", (row("a", 100, 100, "orig"), row("a", 100, 300, "fix")))
    assert pit_join([Query("a", 150)], view, "event")[0].values["v"] == "fix"
    assert pit_join([Query("a", 150)], view, "created")[0].values["v"] == "orig"
    assert pit_join([Query("a", 300)], view, "created")[0].values["v"] == "fix"


def test_boundary_inclusive_vs_strict():
    view = FeatureView("v", (row("a", 10, 10), row("a", 20, 20)))
    assert pit_join([Query("a", 20)], view)[0].event_ts == 20
    assert pit_join([Query("a", 20)], view, inclusive=False)[0].event_ts == 10


def test_ttl_window_is_relative_to_each_query_and_inclusive():
    view = FeatureView("v", (row("a", 100, 100),), ttl=50)
    got = pit_join([Query("a", 150), Query("a", 151), Query("a", 99)], view)
    assert [r is not None for r in got] == [True, False, False]


def test_ttl_null_even_when_newer_row_not_yet_visible():
    # at t=200 only the old row is visible and it is outside the TTL -> null
    view = FeatureView("v", (row("a", 100, 100), row("a", 190, 260)), ttl=50)
    assert pit_join([Query("a", 200)], view, "created") == [None]
    assert pit_join([Query("a", 200)], view, "event")[0].event_ts == 190


def test_created_before_event_uses_event_time():
    view = FeatureView("v", (row("a", 100, 40),))  # precomputed row, valid from 100
    assert pit_join([Query("a", 60)], view, "created") == [None]
    assert pit_join([Query("a", 100)], view, "created")[0].event_ts == 100


def test_snapshot_drops_rows_written_later():
    view = FeatureView("v", (row("a", 1, 5), row("a", 2, 50)), ttl=9)
    snap = view.snapshot(10)
    assert [r.created_ts for r in snap.rows] == [5] and snap.ttl == 9


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        eligibility("processing")


# ---------------------------------------------------------------- materialization


def daily_view():
    # event stamped at window end, written 2.5h later; second day written 7h later
    return FeatureView(
        "d",
        (row("a", 24 * H, 24 * H + int(2.5 * H)), row("a", 48 * H, 48 * H + 7 * H)),
        ttl=48 * H,
    )


def test_incremental_event_window_loses_rows_written_after_their_window():
    runs = list(range(0, 72 * H + 1, H))
    res = materialize(daily_view(), runs, "event_window")
    assert len(res.lost) == 2 and res.deliveries == []


@pytest.mark.parametrize(
    ("lookback_h", "lost"),
    [(0, 2), (1, 2), (2, 1), (5, 1), (6, 0), (24, 0)],
)
def test_lookback_must_cover_the_write_delay(lookback_h, lost):
    # run at 03:00 covers [02:00 - lookback, 03:00]: rows written 2.5h / 7h late need
    # lookback >= (delay rounded up to the next run) - one run interval = 2h / 6h
    runs = list(range(0, 72 * H + 1, H))
    res = materialize(daily_view(), runs, "event_window", lookback=lookback_h * H)
    assert len(res.lost) == lost


def test_created_window_delivers_each_row_at_first_run_after_write():
    runs = list(range(0, 72 * H + 1, H))
    res = materialize(daily_view(), runs, "created_window")
    assert res.lost == []
    assert sorted((d.at, d.row.event_ts) for d in res.deliveries) == [
        (27 * H, 24 * H),
        (55 * H, 48 * H),
    ]


def test_run_reads_offline_store_as_of_its_end_time():
    view = FeatureView("v", (row("a", 10, 30),))
    res = materialize(view, [20, 40], "event_window", lookback=100)
    assert [d.at for d in res.deliveries] == [40]


def test_pending_rows_are_not_counted_as_lost():
    view = FeatureView("v", (row("a", 10, 10), row("a", 90, 150)))
    for strategy in ("event_window", "created_window"):
        res = materialize(view, [50, 100], strategy)
        assert res.lost == [] and [r.event_ts for r in res.pending] == [90]


def test_one_write_per_entity_per_run():
    view = FeatureView("v", tuple(row(e, t, t) for e in "ab" for t in range(1, 10)))
    res = materialize(view, [5, 10], "created_window")
    assert res.rows_written == 4
    assert {(d.at, d.row.entity, d.row.event_ts) for d in res.deliveries} == {
        (5, "a", 5),
        (5, "b", 5),
        (10, "a", 9),
        (10, "b", 9),
    }


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError):
        materialize(daily_view(), [0], "processing_window")


# ---------------------------------------------------------------- online serving


def test_serve_newer_vs_last_write_with_late_old_row():
    new, old = row("a", 200, 200, "new"), row("a", 100, 300, "old-late")
    d = [Delivery(200, new), Delivery(300, old)]
    q = [Query("a", 400)]
    assert serve(q, d, policy="newer")[0].values["v"] == "new"
    assert serve(q, d, policy="last_write")[0].values["v"] == "old-late"


def test_serve_visibility_and_ttl_at_read():
    d = [Delivery(50, row("a", 40, 45))]
    got = serve([Query("a", 49), Query("a", 50), Query("a", 90), Query("a", 91)], d, ttl=50)
    assert [r is not None for r in got] == [False, True, True, False]


def test_push_lag():
    view = FeatureView("v", (row("a", 10, 12), row("a", 20, 15)))
    assert [d.at for d in push(view, lag=3)] == [15, 23]


def test_serve_unknown_policy_rejected():
    with pytest.raises(ValueError):
        serve([], [], policy="first_write")


@pytest.mark.parametrize("seed", range(20))
def test_serving_equals_join_on_delivery_clock(seed):
    """The core identity: online lookups == historical join keyed on delivery time."""
    rng = random.Random(seed)
    view = random_view(rng, n_rows=80, ttl=rng.choice([None, 40]))
    runs = sorted(rng.sample(range(0, 260), 12))
    qs = random_queries(rng, n=150)
    schedules = [
        materialize(view, runs, "event_window", lookback=rng.choice([0, 20])).deliveries,
        materialize(view, runs, "created_window").deliveries,
        push(view, lag=rng.choice([0, 3.5])),
    ]
    for d in schedules:
        assert serve(qs, d, view.ttl) == pit_join(qs, view, available=delivery_clock(d))


def test_last_write_breaks_the_identity():
    view = FeatureView("v", (row("a", 200, 200), row("a", 100, 300)))
    d = push(view)
    q = [Query("a", 400)]
    assert serve(q, d, policy="last_write") != pit_join(q, view, available=delivery_clock(d))


def test_delivery_clock_first_delivery_and_never():
    a, b = row("a", 1, 1), row("a", 2, 2)
    clock = delivery_clock([Delivery(9, a), Delivery(5, a)])
    assert clock(a) == 5 and clock(b) == math.inf


# ---------------------------------------------------------------- skew audit


def test_skew_report_classifies_each_case():
    r1, r2, r3 = row("a", 1, 1), row("a", 5, 5), row("a", 9, 9)
    rep = skew([r1, r2, None, r3, r1], [r1, None, r1, r1, r3])
    assert (rep.match, rep.offline_only, rep.online_only, rep.different_row) == (1, 1, 1, 2)
    assert rep.offline_newer == 1 and rep.median_lead_s == 8
    assert rep.mismatch_rate == pytest.approx(0.8)
    assert skew([], []).mismatch_rate == 0.0


def test_skew_requires_alignment():
    with pytest.raises(ValueError):
        skew([None], [])


def test_demo_output(capsys):
    main([])
    out = capsys.readouterr().out.splitlines()
    assert out[1].split()[-4:] == ["3", "-", "-", "-"]  # d0 01:00: event join leaks
    assert out[3].split()[-4:] == ["41", "41", "-", "3"]  # created join != online at 02:50
    assert out[4].split()[-4:] == ["41", "41", "-", "41"]
    assert out[-1] == "incremental materialization lost 2 of 2 rows"
