#!/usr/bin/env python3
"""Detect input/prediction drift (PSI + two-sample KS) and export it as Prometheus metrics.

Standard library only. Three entry points:

* ``compare``: batch-compare two CSV files (reference vs current), column by column.
* ``demo``: a seeded simulation that shows how PSI and KS react to real shifts, and
  to *no* shift at different window sizes (the false-alarm problem).
* ``serve``: a sliding-window ``DriftMonitor`` fed by a synthetic stream, exposed on
  ``/metrics`` in the Prometheus text exposition format.

Examples::

    python drift.py compare ref.csv cur.csv --bins 10
    python drift.py demo
    python drift.py serve --port 9108 --shift-after 3000
"""

from __future__ import annotations

import argparse
import bisect
import csv
import math
import random
import statistics
import sys
import threading
import time
from collections import Counter, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Common industry rule of thumb for PSI (credit-risk heritage).
PSI_WARN = 0.10
PSI_DRIFT = 0.25
EPS = 1e-4  # floor for empty-bin proportions so ln(q/p) stays finite

# ---------------------------------------------------------------------------
# Population Stability Index
# ---------------------------------------------------------------------------


def quantile_edges(reference: Sequence[float], bins: int = 10) -> list[float]:
    """Inner cut points at reference quantiles (equal-mass bins), ties de-duplicated.

    ``bins`` quantile bins need ``bins - 1`` cut points. Bins are
    ``(-inf, e1], (e1, e2], ..., (e_k, +inf)`` so unseen values in production
    still land in the outermost bins instead of being dropped.
    """
    if bins < 2:
        raise ValueError("bins must be >= 2")
    if len(reference) < 2:
        raise ValueError("need at least 2 reference values")
    cuts = statistics.quantiles(reference, n=bins, method="inclusive")
    return sorted(set(cuts))


def bin_counts(values: Iterable[float], edges: Sequence[float]) -> list[int]:
    counts = [0] * (len(edges) + 1)
    for v in values:
        counts[bisect.bisect_left(edges, v)] += 1
    return counts


def psi_from_counts(
    ref_counts: Sequence[int], cur_counts: Sequence[int], eps: float = EPS
) -> float:
    """PSI = sum_i (q_i - p_i) * ln(q_i / p_i), p = reference share, q = current share.

    It is the symmetrised KL divergence KL(q||p) + KL(p||q) over the bins.
    """
    if len(ref_counts) != len(cur_counts):
        raise ValueError("count vectors differ in length")
    n_ref, n_cur = sum(ref_counts), sum(cur_counts)
    if n_ref == 0 or n_cur == 0:
        raise ValueError("empty sample")
    total = 0.0
    for r, c in zip(ref_counts, cur_counts, strict=True):
        p = max(r / n_ref, eps)
        q = max(c / n_cur, eps)
        total += (q - p) * math.log(q / p)
    return total


def psi(reference: Sequence[float], current: Sequence[float], bins: int = 10) -> float:
    edges = quantile_edges(reference, bins)
    return psi_from_counts(bin_counts(reference, edges), bin_counts(current, edges))


def psi_categorical(reference: Iterable[str], current: Iterable[str]) -> float:
    """PSI over category frequencies; categories only seen on one side get the eps floor."""
    rc, cc = Counter(reference), Counter(current)
    cats = sorted(set(rc) | set(cc))
    return psi_from_counts([rc[k] for k in cats], [cc[k] for k in cats])


def psi_null_mean(bins: int, n_ref: int, n_cur: int) -> float:
    """Expected PSI when there is *no* drift, from sampling noise alone.

    For small differences (q-p)·ln(q/p) ≈ (q-p)²/p, and with equal-mass bins
    Var(q_i - p_i) ≈ p_i(1-p_i)(1/n_cur + 1/n_ref), so
    E[PSI] ≈ sum_i (1-p_i)(1/n_cur + 1/n_ref) = (B-1)(1/n_cur + 1/n_ref).
    """
    return (bins - 1) * (1 / n_cur + 1 / n_ref)


# ---------------------------------------------------------------------------
# Two-sample Kolmogorov-Smirnov
# ---------------------------------------------------------------------------


def ks_statistic(a: Sequence[float], b: Sequence[float]) -> float:
    """D = sup_x |F_a(x) - F_b(x)|, computed on the merged sorted samples (tie-safe)."""
    if not a or not b:
        raise ValueError("empty sample")
    xs, ys = sorted(a), sorted(b)
    n, m = len(xs), len(ys)
    i = j = 0
    d = 0.0
    while i < n and j < m:
        x = min(xs[i], ys[j])
        # step past every copy of x in both samples before comparing the ECDFs
        while i < n and xs[i] == x:
            i += 1
        while j < m and ys[j] == x:
            j += 1
        d = max(d, abs(i / n - j / m))
    return d


def kolmogorov_q(lam: float) -> float:
    """Survival function of the Kolmogorov distribution: 2·Σ (-1)^(k-1) e^(-2k²λ²)."""
    if lam < 0.2:  # series converges slowly here and Q(0.2) = 1 - 6e-15
        return 1.0
    total, sign = 0.0, 1.0
    for k in range(1, 101):
        term = sign * math.exp(-2.0 * k * k * lam * lam)
        total += term
        if abs(term) < 1e-12:
            break
        sign = -sign
    return min(1.0, max(0.0, 2.0 * total))


def ks_2samp(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Return (D, asymptotic two-sided p-value).

    Uses the effective sample size ne = nm/(n+m) and Stephens' small-sample
    correction λ = (√ne + 0.12 + 0.11/√ne)·D (Numerical Recipes, §14.3).
    """
    d = ks_statistic(a, b)
    ne = len(a) * len(b) / (len(a) + len(b))
    root = math.sqrt(ne)
    return d, kolmogorov_q((root + 0.12 + 0.11 / root) * d)


# ---------------------------------------------------------------------------
# Streaming monitor
# ---------------------------------------------------------------------------

SEVERITY = {"ok": 0, "warn": 1, "drift": 2, "insufficient_data": -1}


def classify(psi_value: float, warn: float = PSI_WARN, drift: float = PSI_DRIFT) -> str:
    if psi_value >= drift:
        return "drift"
    if psi_value >= warn:
        return "warn"
    return "ok"


@dataclass
class FeatureResult:
    feature: str
    kind: str  # "numeric" | "categorical"
    n_current: int
    null_fraction: float
    status: str
    psi: float = math.nan
    ks_d: float = math.nan
    ks_p: float = math.nan
    psi_noise_floor: float = math.nan


@dataclass
class _Feature:
    name: str
    kind: str
    reference: list
    edges: list[float] = field(default_factory=list)
    ref_counts: list[int] = field(default_factory=list)


def _is_missing(v) -> bool:
    return v is None or v == "" or (isinstance(v, float) and math.isnan(v))


class DriftMonitor:
    """Compare a sliding window of live records against a frozen reference sample.

    ``reference`` maps feature name → list of values. A feature is numeric if
    every non-missing reference value is an int/float, otherwise categorical.
    Status is driven by PSI; KS is exported alongside as a second opinion.
    Missing values are excluded from PSI/KS and tracked as ``null_fraction``.
    """

    def __init__(
        self,
        reference: dict[str, Sequence],
        window: int = 2000,
        bins: int = 10,
        min_samples: int = 500,
        warn: float = PSI_WARN,
        drift: float = PSI_DRIFT,
    ):
        if min_samples > window:
            raise ValueError("min_samples cannot exceed window")
        self.bins, self.window, self.min_samples = bins, window, min_samples
        self.warn, self.drift = warn, drift
        self.evaluations = 0
        self._lock = threading.Lock()
        self._features: dict[str, _Feature] = {}
        self._windows: dict[str, deque] = {}
        for name, values in reference.items():
            clean = [v for v in values if not _is_missing(v)]
            if not clean:
                raise ValueError(f"feature {name!r} has no reference values")
            numeric = all(isinstance(v, int | float) and not isinstance(v, bool) for v in clean)
            f = _Feature(name, "numeric" if numeric else "categorical", clean)
            if numeric:
                f.edges = quantile_edges(clean, bins)
                f.ref_counts = bin_counts(clean, f.edges)
            self._features[name] = f
            self._windows[name] = deque(maxlen=window)

    @property
    def features(self) -> list[str]:
        return list(self._features)

    def observe(self, record: dict) -> None:
        """Add one live record; features absent from the record count as missing."""
        with self._lock:
            for name, win in self._windows.items():
                win.append(record.get(name))

    def evaluate(self) -> list[FeatureResult]:
        with self._lock:
            snapshot = {k: list(v) for k, v in self._windows.items()}
            self.evaluations += 1
        out = []
        for name, f in self._features.items():
            raw = snapshot[name]
            cur = [v for v in raw if not _is_missing(v)]
            nulls = (len(raw) - len(cur)) / len(raw) if raw else 0.0
            r = FeatureResult(name, f.kind, len(cur), nulls, "insufficient_data")
            if len(cur) >= self.min_samples:
                if f.kind == "numeric":
                    r.psi = psi_from_counts(f.ref_counts, bin_counts(cur, f.edges))
                    r.ks_d, r.ks_p = ks_2samp(f.reference, cur)
                    r.psi_noise_floor = psi_null_mean(len(f.ref_counts), len(f.reference), len(cur))
                else:
                    r.psi = psi_categorical(map(str, f.reference), map(str, cur))
                r.status = classify(r.psi, self.warn, self.drift)
            out.append(r)
        return out


# ---------------------------------------------------------------------------
# Prometheus text exposition format (version 0.0.4)
# ---------------------------------------------------------------------------

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def _escape_label(v: str) -> str:
    return v.replace("\\", r"\\").replace('"', r"\"").replace("\n", r"\n")


def _fmt(v: float) -> str:
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "+Inf" if v > 0 else "-Inf"
    return repr(float(v))


def render_prometheus(results: list[FeatureResult], evaluations: int = 0) -> str:
    gauges = [
        ("drift_psi", "Population Stability Index, current window vs reference.", "psi"),
        ("drift_ks_statistic", "Two-sample Kolmogorov-Smirnov D statistic.", "ks_d"),
        ("drift_ks_pvalue", "Asymptotic two-sided KS p-value.", "ks_p"),
        ("drift_psi_noise_floor", "Expected PSI under no drift for this window size.",
         "psi_noise_floor"),
        ("drift_window_samples", "Non-missing samples in the current window.", "n_current"),
        ("drift_null_fraction", "Fraction of missing values in the current window.",
         "null_fraction"),
    ]  # fmt: skip
    lines: list[str] = []
    for metric, help_text, attr in gauges:
        lines += [f"# HELP {metric} {help_text}", f"# TYPE {metric} gauge"]
        for r in results:
            numeric_only = attr.startswith("ks") or attr == "psi_noise_floor"
            if numeric_only and r.kind != "numeric":
                continue  # KS and the noise floor are only defined for numeric features
            val = getattr(r, attr)
            lines.append(f'{metric}{{feature="{_escape_label(r.feature)}"}} {_fmt(val)}')
    lines += [
        "# HELP drift_severity -1 insufficient data, 0 ok, 1 warn, 2 drift.",
        "# TYPE drift_severity gauge",
    ]
    for r in results:
        lines.append(f'drift_severity{{feature="{_escape_label(r.feature)}"}} {SEVERITY[r.status]}')
    lines += [
        "# HELP drift_evaluations_total Number of drift evaluations performed.",
        "# TYPE drift_evaluations_total counter",
        f"drift_evaluations_total {evaluations}",
    ]
    return "\n".join(lines) + "\n"


def make_server(monitor: DriftMonitor, host: str = "127.0.0.1", port: int = 9108):
    """A ThreadingHTTPServer whose /metrics handler evaluates the monitor on scrape."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 (http.server API)
            if self.path.split("?", 1)[0] != "/metrics":
                self.send_error(404)
                return
            body = render_prometheus(monitor.evaluate(), monitor.evaluations).encode()
            self.send_response(200)
            self.send_header("Content-Type", CONTENT_TYPE)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # keep stdout clean
            pass

    return ThreadingHTTPServer((host, port), Handler)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def read_csv_columns(path: str) -> dict[str, list]:
    """Read a CSV into columns; a column is numeric if every non-empty cell parses."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path}: no rows")
    cols: dict[str, list] = {}
    for name in rows[0]:
        raw = [row[name] for row in rows]
        try:
            cols[name] = [None if v == "" else float(v) for v in raw]
        except ValueError:
            cols[name] = [None if v == "" else v for v in raw]
    return cols


def compare(ref_path: str, cur_path: str, bins: int) -> int:
    ref, cur = read_csv_columns(ref_path), read_csv_columns(cur_path)
    shared = [c for c in ref if c in cur]
    n_cur = max(len(v) for v in cur.values())
    mon = DriftMonitor({c: ref[c] for c in shared}, window=n_cur, bins=bins, min_samples=1)
    for i in range(n_cur):
        mon.observe({c: cur[c][i] for c in shared})
    print(
        f"{'feature':<16}{'kind':<13}{'n':>7}{'nulls':>7}{'PSI':>8}{'KS D':>8}{'KS p':>10}  status"
    )
    worst = 0
    for r in mon.evaluate():
        ks_d = f"{r.ks_d:8.3f}" if r.kind == "numeric" else f"{'-':>8}"
        ks_p = f"{r.ks_p:10.2g}" if r.kind == "numeric" else f"{'-':>10}"
        print(
            f"{r.feature:<16}{r.kind:<13}{r.n_current:>7}{r.null_fraction:>7.1%}"
            f"{r.psi:>8.3f}{ks_d}{ks_p}  {r.status}"
        )
        worst = max(worst, SEVERITY[r.status])
    return worst  # exit code: 0 ok, 1 warn, 2 drift (usable as a CI/pipeline gate)


def demo(seed: int = 7, bins: int = 10, n_ref: int = 50_000) -> None:
    rng = random.Random(seed)
    ref = [rng.gauss(0, 1) for _ in range(n_ref)]
    edges = quantile_edges(ref, bins)
    ref_counts = bin_counts(ref, edges)

    print(f"reference: N(0,1), n={n_ref:,}, {bins} quantile bins, seed={seed}\n")
    print("1) Real shifts: PSI vs KS by current-window size")
    scenarios = [
        ("no shift", 0.0, 1.0),
        ("mean +0.05σ", 0.05, 1.0),
        ("mean +0.1σ", 0.1, 1.0),
        ("mean +0.25σ", 0.25, 1.0),
        ("mean +0.5σ", 0.5, 1.0),
        ("std x1.25", 0.0, 1.25),
    ]
    sizes = (500, 5_000, 50_000)
    head = "".join(f"{'n=' + format(n, ','):>22}" for n in sizes)
    print(f"{'scenario':<14}{head}")
    print(f"{'':<14}" + "".join(f"{'PSI':>10}{'KS p':>12}" for _ in sizes))
    for label, mu, sd in scenarios:
        cells = []
        for n in sizes:
            cur = [rng.gauss(mu, sd) for _ in range(n)]
            p = psi_from_counts(ref_counts, bin_counts(cur, edges))
            _, pv = ks_2samp(ref, cur)
            cells.append(f"{p:>10.4f}{pv:>12.2g}")
        print(f"{label:<14}" + "".join(cells))

    trials = 200
    print(f"\n2) No drift at all: PSI from sampling noise ({trials} trials per window size)")
    print(
        f"{'window':>8}{'theory E[PSI]':>15}{'mean PSI':>10}{'p99 PSI':>10}"
        f"{'P(PSI>=0.1)':>13}{'P(KS p<0.05)':>14}"
    )
    small_ref = ref[:10_000]
    s_edges = quantile_edges(small_ref, bins)
    s_counts = bin_counts(small_ref, s_edges)
    for n in (50, 100, 200, 500, 2_000):
        psis, ks_hits = [], 0
        for _ in range(trials):
            cur = [rng.gauss(0, 1) for _ in range(n)]
            psis.append(psi_from_counts(s_counts, bin_counts(cur, s_edges)))
            ks_hits += ks_2samp(small_ref, cur)[1] < 0.05
        psis.sort()
        theory = psi_null_mean(len(s_counts), len(small_ref), n)
        p99 = psis[int(0.99 * (trials - 1))]
        fa = sum(p >= PSI_WARN for p in psis) / trials
        print(
            f"{n:>8}{theory:>15.4f}{statistics.fmean(psis):>10.4f}{p99:>10.4f}"
            f"{fa:>13.1%}{ks_hits / trials:>14.1%}"
        )
    print(f"(reference subsample n={len(small_ref):,} for part 2)")


def serve(port: int, shift_after: int, rate: float, seed: int) -> None:
    rng = random.Random(seed)
    reference = {
        "latency_ms": [rng.lognormvariate(4, 0.5) for _ in range(20_000)],
        "prompt_tokens": [int(rng.expovariate(1 / 400)) + 1 for _ in range(20_000)],
        "region": [rng.choice(["us", "us", "eu", "ap"]) for _ in range(20_000)],
    }
    mon = DriftMonitor(reference, window=2_000, min_samples=500)
    srv = make_server(mon, "127.0.0.1", port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"serving http://127.0.0.1:{port}/metrics; prompt_tokens shifts after {shift_after}")
    i = 0
    try:
        while True:
            shifted = i >= shift_after
            mon.observe(
                {
                    "latency_ms": rng.lognormvariate(4, 0.5),
                    "prompt_tokens": int(rng.expovariate(1 / (900 if shifted else 400))) + 1,
                    "region": rng.choice(["us", "us", "eu", "ap"]),
                }
            )
            i += 1
            time.sleep(1 / rate)
    except KeyboardInterrupt:
        srv.shutdown()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="compare two CSV files column by column")
    c.add_argument("reference")
    c.add_argument("current")
    c.add_argument("--bins", type=int, default=10)
    d = sub.add_parser("demo", help="seeded PSI vs KS simulation")
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--bins", type=int, default=10)
    s = sub.add_parser("serve", help="sliding-window monitor on /metrics")
    s.add_argument("--port", type=int, default=9108)
    s.add_argument("--shift-after", type=int, default=3000)
    s.add_argument("--rate", type=float, default=500.0, help="records per second")
    s.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    if args.cmd == "compare":
        return compare(args.reference, args.current, args.bins)
    if args.cmd == "demo":
        demo(args.seed, args.bins)
        return 0
    serve(args.port, args.shift_after, args.rate, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
