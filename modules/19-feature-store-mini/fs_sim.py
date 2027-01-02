"""Training/serving skew simulation: which historical join reproduces production?

Scenario: card-fraud scoring. Each transaction is a request scored online and, later,
a training row. Three feature views feed the model:

* ``txn_1h``        streaming count of the user's transactions in the trailing hour,
                    computed per transaction (it includes that transaction), written
                    ``stream_lag`` seconds later and pushed straight to the online store.
* ``txn_1d``        daily batch job: yesterday's transaction count, stamped at the
                    window end (00:00), written by a job finishing 02:00-04:00
                    (some days much later), materialized to the online store hourly.
* ``chargebacks``   chargebacks arrive 3-30 days after a fraudulent transaction, and the
                    upstream pipeline writes a corrected row **backdated** to the
                    transaction's time. Pushed online when written.

Some users suffer an account takeover (ATO): a burst of fraudulent transactions.
A logistic regression is trained on the first ``train_days`` and evaluated on the
rest, twice: on features from the training join (what offline evaluation reports) and
on what the online store actually served (what production gets).
"""

from __future__ import annotations

import argparse
import math
import random
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from fstore import (
    Delivery,
    FeatureRow,
    FeatureView,
    Query,
    delivery_clock,
    materialize,
    pit_join,
    push,
    serve,
    skew,
)

H = 3600
D = 86400


@dataclass(frozen=True)
class SimConfig:
    users: int = 400
    days: int = 14
    train_days: int = 10
    base_rate_per_day: float = 6.0
    ato_fraction: float = 0.06
    ato_burst_txns: tuple[int, int] = (15, 45)
    ato_burst_hours: float = 6.0
    repeat_ato: float = 0.0  # fraction of ATO victims hit again 5-8 days later
    noise_fraud: float = 0.002  # background fraud rate on normal transactions
    chargeback_prob: float = 0.9
    chargeback_delay_days: tuple[float, float] = (3.0, 30.0)
    stream_lag_mean_s: float = 20.0
    batch_done_h: tuple[float, float] = (2.0, 4.0)
    batch_late_prob: float = 0.1
    batch_late_h: tuple[float, float] = (6.0, 10.0)
    materialize_every_s: int = H
    seed: int = 7


@dataclass
class Dataset:
    queries: list[Query]
    labels: list[int]
    views: dict[str, FeatureView]
    deliveries: dict[str, list[Delivery]]
    lost: dict[str, int]


def _ato_times(rng: random.Random, cfg: SimConfig, start: float) -> list[float]:
    n = rng.randint(*cfg.ato_burst_txns)
    return sorted(start + rng.uniform(0, cfg.ato_burst_hours * H) for _ in range(n))


def generate(cfg: SimConfig, materialize_strategy: str = "created_window", lookback: int = 0):
    rng = random.Random(cfg.seed)
    horizon = cfg.days * D
    txns: list[tuple[str, int, int]] = []  # (user, ts, label)
    for u in range(cfg.users):
        user = f"u{u:04d}"
        t = rng.expovariate(cfg.base_rate_per_day / D)
        while t < horizon:
            txns.append((user, int(t), int(rng.random() < cfg.noise_fraud)))
            t += rng.expovariate(cfg.base_rate_per_day / D)
        if rng.random() < cfg.ato_fraction:
            first = rng.uniform(1 * D, (cfg.days - 1) * D)
            bursts = [first]
            if rng.random() < cfg.repeat_ato:
                bursts.append(first + rng.uniform(5 * D, 8 * D))
            for b in bursts:
                txns.extend((user, int(s), 1) for s in _ato_times(rng, cfg, b) if s < horizon)
    txns.sort(key=lambda x: (x[1], x[0]))

    by_user: dict[str, list[int]] = {}
    for user, ts, _ in txns:
        by_user.setdefault(user, []).append(ts)

    # txn_1h: one row per transaction, counting (ts - 1h, ts], written after stream lag.
    stream_rows = []
    for user, ts_list in by_user.items():
        for k, ts in enumerate(ts_list):
            n = k + 1 - bisect_right(ts_list, ts - H)
            lag = max(1, int(rng.expovariate(1 / cfg.stream_lag_mean_s)))
            stream_rows.append(FeatureRow(user, ts, ts + lag, {"txn_1h": n}))

    # txn_1d: daily batch, stamped at window end, written when the job finishes.
    batch_rows = []
    for d in range(cfg.days):
        end = (d + 1) * D
        done_h = rng.uniform(*cfg.batch_done_h)
        if rng.random() < cfg.batch_late_prob:
            done_h = rng.uniform(*cfg.batch_late_h)
        for user, ts_list in by_user.items():
            n = bisect_left(ts_list, end) - bisect_left(ts_list, end - D)
            batch_rows.append(FeatureRow(user, end, end + int(done_h * H), {"txn_1d": n}))

    # chargebacks: backdated corrections. Row value = chargebacks known at write time
    # for this user's transactions in (event_ts - 30d, event_ts].
    cb_rows = []
    cbs_by_user: dict[str, list[tuple[int, int]]] = {}  # (txn_ts, arrival)
    for user, ts, y in txns:
        if y and rng.random() < cfg.chargeback_prob:
            arrival = ts + int(rng.uniform(*cfg.chargeback_delay_days) * D)
            cbs_by_user.setdefault(user, []).append((ts, arrival))
    for user, cbs in cbs_by_user.items():
        for ts, arrival in cbs:
            n = sum(1 for s, a in cbs if ts - 30 * D < s <= ts and a <= arrival)
            cb_rows.append(FeatureRow(user, ts, arrival, {"chargebacks": n}))

    snapshot = horizon + 31 * D  # training set is built after every chargeback landed
    views = {
        "txn_1h": FeatureView("txn_1h", tuple(stream_rows), ttl=H).snapshot(snapshot),
        "txn_1d": FeatureView("txn_1d", tuple(batch_rows), ttl=2 * D).snapshot(snapshot),
        "chargebacks": FeatureView("chargebacks", tuple(cb_rows), ttl=30 * D).snapshot(snapshot),
    }
    runs = list(range(0, horizon + 1, cfg.materialize_every_s))
    mat = materialize(views["txn_1d"], runs, materialize_strategy, lookback=lookback)
    deliveries = {
        "txn_1h": push(views["txn_1h"]),
        "txn_1d": mat.deliveries,
        "chargebacks": push(views["chargebacks"]),
    }
    queries = [Query(u, ts) for u, ts, _ in txns]
    labels = [y for _, _, y in txns]
    return Dataset(queries, labels, views, deliveries, {"txn_1d": len(mat.lost)})


# --------------------------------------------------------------------------------------
# Model: logistic regression (IRLS) and AUC, standard library only
# --------------------------------------------------------------------------------------


def featurize(rows_by_view: dict[str, list[FeatureRow | None]]) -> list[list[float]]:
    names = ("txn_1h", "txn_1d", "chargebacks")
    n = len(rows_by_view[names[0]])
    out = []
    for i in range(n):
        x = [1.0]
        for name in names:
            r = rows_by_view[name][i]
            x.append(math.log1p(r.values[name]) if r is not None else 0.0)
        out.append(x)
    return out


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                for k in range(c, n + 1):
                    m[r][k] -= f * m[c][k]
    return [m[i][n] / m[i][i] for i in range(n)]


def fit_logreg(x: Sequence[Sequence[float]], y: Sequence[int], l2: float = 1e-3, iters: int = 25):
    """Newton-Raphson / IRLS with a small ridge penalty (intercept unpenalized)."""
    k = len(x[0])
    w = [0.0] * k
    for _ in range(iters):
        grad = [0.0] * k
        hess = [[0.0] * k for _ in range(k)]
        for xi, yi in zip(x, y, strict=True):
            z = sum(a * b for a, b in zip(w, xi, strict=True))
            p = 1 / (1 + math.exp(-z)) if z > -700 else 0.0
            s = p * (1 - p)
            for a in range(k):
                grad[a] += (p - yi) * xi[a]
                for b in range(a, k):
                    hess[a][b] += s * xi[a] * xi[b]
        for a in range(k):
            for b in range(a):
                hess[a][b] = hess[b][a]
            if a:
                grad[a] += l2 * w[a]
                hess[a][a] += l2
            hess[a][a] += 1e-9
        step = _solve(hess, grad)
        w = [wi - si for wi, si in zip(w, step, strict=True)]
        if max(abs(s) for s in step) < 1e-8:
            break
    return w


def predict(w: Sequence[float], x: Sequence[Sequence[float]]) -> list[float]:
    return [sum(a * b for a, b in zip(w, xi, strict=True)) for xi in x]


def auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """ROC AUC via the Mann-Whitney U statistic, ties counted as half."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    pos = sum(labels)
    neg = len(labels) - pos
    if not pos or not neg:
        raise ValueError("AUC needs both classes")
    r_pos = sum(r for r, y in zip(ranks, labels, strict=True) if y)
    return (r_pos - pos * (pos + 1) / 2) / (pos * neg)


# --------------------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------------------

JOINS = {
    "event (Feast default)": {"mode": "event"},
    "event, strict <": {"mode": "event", "inclusive": False},
    "created <= t": {"mode": "created"},
    "delivery log": {"delivery": True},
}


def join_all(ds: Dataset, spec: dict) -> dict[str, list[FeatureRow | None]]:
    out = {}
    for name, view in ds.views.items():
        if spec.get("delivery"):
            out[name] = pit_join(ds.queries, view, available=delivery_clock(ds.deliveries[name]))
        else:
            out[name] = pit_join(
                ds.queries, view, spec["mode"], inclusive=spec.get("inclusive", True)
            )
    return out


def serve_all(ds: Dataset) -> dict[str, list[FeatureRow | None]]:
    return {n: serve(ds.queries, ds.deliveries[n], v.ttl) for n, v in ds.views.items()}


def run(cfg: SimConfig, strategy: str = "created_window", lookback: int = 0) -> dict:
    ds = generate(cfg, strategy, lookback)
    served = serve_all(ds)
    split = cfg.train_days * D
    train = [i for i, q in enumerate(ds.queries) if q.ts < split]
    test = [i for i, q in enumerate(ds.queries) if q.ts >= split]
    x_served = featurize(served)
    y = ds.labels
    results = {}
    for jname, spec in JOINS.items():
        joined = join_all(ds, spec)
        x = featurize(joined)
        w = fit_logreg([x[i] for i in train], [y[i] for i in train])
        yt = [y[i] for i in test]
        results[jname] = {
            "skew": {n: skew(joined[n], served[n]) for n in ds.views},
            "auc_offline": auc(predict(w, [x[i] for i in test]), yt),
            "auc_served": auc(predict(w, [x_served[i] for i in test]), yt),
            "weights": w,
        }
    return {
        "n": len(ds.queries),
        "fraud": sum(y),
        "n_train": len(train),
        "n_test": len(test),
        "lost": ds.lost,
        "rows": {n: len(v.rows) for n, v in ds.views.items()},
        "results": results,
    }


def _report(cfg: SimConfig, strategy: str, lookback: int) -> None:
    out = run(cfg, strategy, lookback)
    print(
        f"{out['n']} transactions ({out['fraud']} fraud), train {out['n_train']} / "
        f"test {out['n_test']}; materialization={strategy} lookback={lookback // H}h; "
        f"txn_1d rows lost by materialization: {out['lost']['txn_1d']} of {out['rows']['txn_1d']}"
    )
    print("\nmismatch vs what the online store served (all requests)")
    print(f"{'training join':<24}{'txn_1h':>10}{'txn_1d':>10}{'chargebacks':>13}")
    for jname, r in out["results"].items():
        s = r["skew"]
        cells = "".join(
            f"{s[v].mismatch_rate:>{w}.1%}"
            for v, w in (("txn_1h", 10), ("txn_1d", 10), ("chargebacks", 13))
        )
        print(f"{jname:<24}{cells}")
    print("\ntest AUC of a model trained on each join")
    print(f"{'training join':<24}{'offline eval':>14}{'production':>12}{'gap':>8}")
    for jname, r in out["results"].items():
        gap = r["auc_offline"] - r["auc_served"]
        print(f"{jname:<24}{r['auc_offline']:>14.3f}{r['auc_served']:>12.3f}{gap:>+8.3f}")
    ev = out["results"]["event (Feast default)"]["skew"]
    print(
        "\nevent join vs serving, rows where training saw a *newer* row than serving: "
        + ", ".join(
            f"{v} {ev[v].offline_newer} (median lead {ev[v].median_lead_s / H:.2f}h)" for v in ev
        )
    )


def _seed_summary(cfg: SimConfig, strategy: str, lookback: int, seeds: int) -> None:
    gaps: dict[str, list[tuple[float, float]]] = {j: [] for j in JOINS}
    lost = []
    for s in range(seeds):
        out = run(SimConfig(**{**cfg.__dict__, "seed": cfg.seed + s}), strategy, lookback)
        lost.append(out["lost"]["txn_1d"])
        for j, r in out["results"].items():
            gaps[j].append((r["auc_offline"], r["auc_served"]))
    print(f"{seeds} seeds; txn_1d rows lost per run: {min(lost)}-{max(lost)}")
    print(f"{'training join':<24}{'offline eval':>16}{'production':>16}{'gap (min..max)':>20}")
    for j, v in gaps.items():
        off = sum(a for a, _ in v) / len(v)
        srv = sum(b for _, b in v) / len(v)
        g = [a - b for a, b in v]
        print(f"{j:<24}{off:>16.3f}{srv:>16.3f}{min(g):>+10.3f}..{max(g):+.3f}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--users", type=int, default=SimConfig.users)
    p.add_argument("--seed", type=int, default=SimConfig.seed)
    p.add_argument("--seeds", type=int, default=1, help="> 1: AUC summary over seeds")
    p.add_argument(
        "--materialize", choices=("created_window", "event_window"), default="created_window"
    )
    p.add_argument("--lookback-hours", type=float, default=0.0)
    a = p.parse_args(argv)
    cfg = SimConfig(users=a.users, seed=a.seed)
    if a.seeds > 1:
        _seed_summary(cfg, a.materialize, int(a.lookback_hours * H), a.seeds)
    else:
        _report(cfg, a.materialize, int(a.lookback_hours * H))


if __name__ == "__main__":
    main()
