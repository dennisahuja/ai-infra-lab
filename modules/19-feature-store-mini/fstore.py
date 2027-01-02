"""Point-in-time joins, materialization and online serving for a minimal feature store.

Timestamps are integer seconds. A feature view is an append-only offline log of
``FeatureRow(entity, event_ts, created_ts, values)``:

* ``event_ts``   is when the value is *true of the world* (Feast ``timestamp_field``).
* ``created_ts`` is when the row was *written* to the offline store
  (Feast ``created_timestamp_column``).

Every historical join here is one algorithm: a row becomes *eligible* for an entity
query at time ``t`` once ``t >= eligible_at(row)``; among eligible rows the one with
the largest ``(event_ts, created_ts)`` wins, and it is dropped if older than the TTL.
The join modes differ only in ``eligible_at``:

=============  ==================================  =====================================
mode           eligible_at(row)                    equivalent
=============  ==================================  =====================================
``event``      ``event_ts``                        Feast ``get_historical_features``
``created``    ``max(event_ts, created_ts)``       ... with ``filter_by_created_timestamp``
custom         ``max(event_ts, available(row))``   e.g. the materialization delivery log
=============  ==================================  =====================================

The online store applies the same selection rule to rows *as they are delivered*
(write-if-newer on ``(event_ts, created_ts)``), so a historical join whose
``available`` function is the delivery time reproduces serving exactly. That identity
is what ``test_fstore.py`` checks, and what the simulation uses as ground truth.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

INF = math.inf


@dataclass(frozen=True)
class FeatureRow:
    entity: str
    event_ts: int
    created_ts: int
    values: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def key(self) -> tuple[int, int]:
        """Selection order: latest event time wins, created time breaks ties (as Feast)."""
        return (self.event_ts, self.created_ts)


@dataclass(frozen=True)
class FeatureView:
    name: str
    rows: tuple[FeatureRow, ...]
    ttl: int | None = None  # seconds; None = unbounded lookback

    def snapshot(self, as_of: int) -> FeatureView:
        """The offline store as it existed at ``as_of`` (rows written by then)."""
        return FeatureView(
            self.name, tuple(r for r in self.rows if r.created_ts <= as_of), self.ttl
        )


@dataclass(frozen=True)
class Query:
    """One entity-dataframe row: "what did ``entity`` look like at ``ts``?"."""

    entity: str
    ts: int


@dataclass(frozen=True)
class Delivery:
    """A row landing in the online store at time ``at``."""

    at: float
    row: FeatureRow


# --------------------------------------------------------------------------------------
# Historical (offline) point-in-time join
# --------------------------------------------------------------------------------------


def eligibility(
    mode: str = "event", available: Callable[[FeatureRow], float] | None = None
) -> Callable[[FeatureRow], float]:
    """Return ``eligible_at(row)`` for a join mode."""
    if available is not None:
        return lambda r: max(r.event_ts, available(r))
    if mode == "event":
        return lambda r: r.event_ts
    if mode == "created":
        return lambda r: max(r.event_ts, r.created_ts)
    raise ValueError(f"unknown join mode {mode!r}")


def _visible(elig: float, t: int, inclusive: bool) -> bool:
    return elig <= t if inclusive else elig < t


def _within_ttl(row: FeatureRow, t: int, ttl: int | None) -> bool:
    return ttl is None or row.event_ts >= t - ttl


def pit_join(
    queries: Sequence[Query],
    view: FeatureView,
    mode: str = "event",
    available: Callable[[FeatureRow], float] | None = None,
    inclusive: bool = True,
) -> list[FeatureRow | None]:
    """Point-in-time join: for each query, the row an as-of lookup returns (or None).

    Sort-merge sweep per entity, O((n + m) log(n + m)). ``inclusive=False`` makes the
    boundary strict (a row eligible exactly at ``t`` is not visible at ``t``).
    """
    elig_at = eligibility(mode, available)
    rows_by_entity: dict[str, list[tuple[float, FeatureRow]]] = defaultdict(list)
    for r in view.rows:
        rows_by_entity[r.entity].append((elig_at(r), r))
    q_by_entity: dict[str, list[int]] = defaultdict(list)
    for i, q in enumerate(queries):
        q_by_entity[q.entity].append(i)

    out: list[FeatureRow | None] = [None] * len(queries)
    for entity, qidx in q_by_entity.items():
        rows = sorted(rows_by_entity.get(entity, ()), key=lambda er: er[0])
        qidx.sort(key=lambda i: queries[i].ts)
        best: FeatureRow | None = None
        j = 0
        for i in qidx:
            t = queries[i].ts
            while j < len(rows) and _visible(rows[j][0], t, inclusive):
                if best is None or rows[j][1].key > best.key:
                    best = rows[j][1]
                j += 1
            # `best` has the max event_ts of all visible rows, so if it is outside the
            # TTL window then every visible row is, and Feast would return null too.
            out[i] = best if best is not None and _within_ttl(best, t, view.ttl) else None
    return out


def pit_join_bruteforce(
    queries: Sequence[Query],
    view: FeatureView,
    mode: str = "event",
    available: Callable[[FeatureRow], float] | None = None,
    inclusive: bool = True,
) -> list[FeatureRow | None]:
    """Reference implementation, written the way Feast describes it: filter, then max."""
    elig_at = eligibility(mode, available)
    out: list[FeatureRow | None] = []
    for q in queries:
        cands = [
            r
            for r in view.rows
            if r.entity == q.entity
            and _visible(elig_at(r), q.ts, inclusive)
            and _within_ttl(r, q.ts, view.ttl)
        ]
        out.append(max(cands, key=lambda r: r.key) if cands else None)
    return out


# --------------------------------------------------------------------------------------
# Materialization (offline -> online) and online serving
# --------------------------------------------------------------------------------------


def _latest_per_entity(rows: Iterable[FeatureRow]) -> list[FeatureRow]:
    latest: dict[str, FeatureRow] = {}
    for r in rows:
        cur = latest.get(r.entity)
        if cur is None or r.key > cur.key:
            latest[r.entity] = r
    return list(latest.values())


@dataclass
class MaterializationResult:
    deliveries: list[Delivery]
    selected: set[FeatureRow]  # rows some run's window filter picked (before dedupe)
    lost: list[FeatureRow]  # written before the last run, yet no run picked them
    pending: list[FeatureRow]  # written after the last run: not lost, just not due yet
    rows_written: int


def materialize(
    view: FeatureView,
    run_times: Sequence[int],
    strategy: str = "event_window",
    lookback: int = 0,
    start: int | None = None,
) -> MaterializationResult:
    """Simulate a schedule of batch materialization runs.

    ``event_window`` is Feast ``materialize-incremental``: run k selects rows whose
    **event** timestamp is in ``[end_{k-1} - lookback, end_k]`` (BETWEEN, inclusive),
    reading the offline store as it exists at ``end_k``, and writes the latest row per
    entity. A row written after the run that covered its event time is never picked up
    unless ``lookback`` reaches back over it.

    ``created_window`` selects by **write** time instead: rows that became
    eligible (``max(event_ts, created_ts)``) in ``(end_{k-1}, end_k]``. Nothing is lost.
    """
    if strategy not in ("event_window", "created_window"):
        raise ValueError(f"unknown strategy {strategy!r}")
    runs = sorted(run_times)
    by_event = sorted(view.rows, key=lambda r: r.event_ts)
    deliveries: list[Delivery] = []
    selected: set[FeatureRow] = set()
    prev = start if start is not None else -INF
    for end in runs:
        if strategy == "event_window":
            lo = prev - lookback
            picked = [r for r in by_event if lo <= r.event_ts <= end and r.created_ts <= end]
        else:
            picked = [r for r in view.rows if prev < max(r.event_ts, r.created_ts) <= end]
        selected.update(picked)
        deliveries.extend(Delivery(end, r) for r in _latest_per_entity(picked))
        prev = end
    last = runs[-1] if runs else -INF
    unpicked = [r for r in view.rows if r not in selected]
    lost = [r for r in unpicked if max(r.event_ts, r.created_ts) <= last]
    pending = [r for r in unpicked if max(r.event_ts, r.created_ts) > last]
    return MaterializationResult(deliveries, selected, lost, pending, len(deliveries))


def push(view: FeatureView, lag: float = 0.0) -> list[Delivery]:
    """Stream ingestion (Feast push source): every row lands online ``lag`` s after write."""
    return [Delivery(max(r.event_ts, r.created_ts) + lag, r) for r in view.rows]


def serve(
    queries: Sequence[Query],
    deliveries: Sequence[Delivery],
    ttl: int | None = None,
    policy: str = "newer",
) -> list[FeatureRow | None]:
    """Replay the online store: what does a lookup at each query's ``ts`` return?

    ``policy="newer"`` keeps the row with the larger ``(event_ts, created_ts)``;
    ``"last_write"`` blindly overwrites, so a late, older row regresses the value.
    A delivery at time ``at`` is visible to a read at ``t >= at``. ``ttl`` is enforced
    at read time if given.
    """
    if policy not in ("newer", "last_write"):
        raise ValueError(f"unknown policy {policy!r}")
    events = sorted(deliveries, key=lambda d: d.at)
    order = sorted(range(len(queries)), key=lambda i: queries[i].ts)
    state: dict[str, FeatureRow] = {}
    out: list[FeatureRow | None] = [None] * len(queries)
    j = 0
    for i in order:
        q = queries[i]
        while j < len(events) and events[j].at <= q.ts:
            r = events[j].row
            cur = state.get(r.entity)
            if policy == "last_write" or cur is None or r.key > cur.key:
                state[r.entity] = r
            j += 1
        r = state.get(q.entity)
        out[i] = r if r is not None and _within_ttl(r, q.ts, ttl) else None
    return out


def delivery_clock(deliveries: Iterable[Delivery]) -> Callable[[FeatureRow], float]:
    """``available(row)`` = first time the row reached the online store (inf if never)."""
    first: dict[FeatureRow, float] = {}
    for d in deliveries:
        if d.at < first.get(d.row, INF):
            first[d.row] = d.at
    return lambda r: first.get(r, INF)


# --------------------------------------------------------------------------------------
# Training/serving skew audit
# --------------------------------------------------------------------------------------


@dataclass
class SkewReport:
    n: int
    match: int
    offline_only: int  # training saw a value, serving saw nothing
    online_only: int  # serving saw a value, training saw nothing
    different_row: int  # both saw a row, but not the same one
    offline_newer: int  # ... and training's row was newer (future information)
    median_lead_s: float  # median event_ts lead of training's row over serving's, if newer

    @property
    def mismatch_rate(self) -> float:
        return 1 - self.match / self.n if self.n else 0.0


def skew(offline: Sequence[FeatureRow | None], served: Sequence[FeatureRow | None]) -> SkewReport:
    """Compare a training join with what serving returned, row by row (row identity)."""
    if len(offline) != len(served):
        raise ValueError("offline and served must be aligned")
    match = off_only = on_only = diff = newer = 0
    leads: list[int] = []
    for a, b in zip(offline, served, strict=True):
        if a == b:
            match += 1
        elif b is None:
            off_only += 1
        elif a is None:
            on_only += 1
        else:
            diff += 1
            if a.key > b.key:
                newer += 1
                leads.append(a.event_ts - b.event_ts)
    leads.sort()
    med = float(leads[len(leads) // 2]) if leads else 0.0
    return SkewReport(len(offline), match, off_only, on_only, diff, newer, med)


def _demo() -> None:
    """Tiny worked example: one daily-batch row that lands late."""
    h = 3600
    view = FeatureView(
        "user_txn_1d",
        (
            FeatureRow("u1", 0, 2 * h + 600, {"txn_1d": 3}),  # day -1 stats, written 02:10
            FeatureRow("u1", 24 * h, 26 * h + 2400, {"txn_1d": 41}),  # day 0 stats, 02:40
        ),
        ttl=48 * h,
    )
    queries = [Query("u1", t) for t in (1 * h, 24 * h + 30 * 60, 26 * h + 50 * 60, 27 * h + 60)]
    runs = list(range(0, 48 * h + 1, h))
    inc = materialize(view, runs, "event_window")
    fix = materialize(view, runs, "created_window")

    def fmt(r: FeatureRow | None) -> str:
        return "-" if r is None else str(r.values["txn_1d"])

    cols = {
        "event join": pit_join(queries, view, "event"),
        "created join": pit_join(queries, view, "created"),
        "online (incremental)": serve(queries, inc.deliveries, view.ttl),
        "online (created-window)": serve(queries, fix.deliveries, view.ttl),
    }
    print(f"{'query time':>12} " + " ".join(f"{k:>24}" for k in cols))
    for i, q in enumerate(queries):
        hhmm = f"d{q.ts // 86400} {q.ts % 86400 // h:02d}:{q.ts % h // 60:02d}"
        print(f"{hhmm:>12} " + " ".join(f"{fmt(v[i]):>24}" for v in cols.values()))
    print(f"incremental materialization lost {len(inc.lost)} of {len(view.rows)} rows")


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description="Point-in-time join worked example").parse_args(argv)
    _demo()


if __name__ == "__main__":
    main()
