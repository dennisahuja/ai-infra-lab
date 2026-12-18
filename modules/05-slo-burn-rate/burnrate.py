#!/usr/bin/env python3
"""Multi-window, multi-burn-rate SLO alerting for inference services.

Standard library only. Four entry points:

* ``rules``: generate Prometheus recording + alerting rules for an availability SLI
  (error/total queries) or a latency SLI (a classic histogram and a threshold).
* ``table``: closed-form detection times, i.e. how long each alert takes to fire for a
  given error ratio, and how long until the whole error budget is gone.
* ``simulate``: a seeded 30-day minute-level traffic simulation with background
  noise, short blips and five real incidents. It compares a naive threshold, a single
  long window, and the multi-window multi-burn-rate (MWMBR) policy on detection
  time, reset time and false alarms.
* ``budget``: how much error budget / downtime an objective allows.

Examples::

    python burnrate.py rules --slo llm-gateway-availability --objective 0.999 \\
        --error-query 'sum(rate(llm_requests_total{code=~"5.."}[$window]))' \\
        --total-query 'sum(rate(llm_requests_total[$window]))'
    python burnrate.py rules --slo ttft-500ms --objective 0.99 \\
        --latency-metric vllm:time_to_first_token_seconds --threshold 0.5
    python burnrate.py table --objective 0.999
    python burnrate.py simulate --seed 7
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

WINDOW_PLACEHOLDER = "$window"

# ---------------------------------------------------------------------------
# Core math
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BurnWindow:
    """One row of an MWMBR policy: alert if both windows burn faster than ``burn``."""

    severity: str
    long_minutes: int
    short_minutes: int
    burn: float

    def budget_fraction(self, period_minutes: int) -> float:
        """Share of the period's error budget spent when the long window just trips."""
        return self.burn * self.long_minutes / period_minutes


def burn_for_budget(budget_fraction: float, window_minutes: int, period_minutes: int) -> float:
    """Burn rate that spends ``budget_fraction`` of the budget in ``window_minutes``.

    Burn rate 1 spends exactly the whole budget over the whole period, so spending a
    fraction ``f`` in window ``w`` needs ``f * period / w``. For 2% in 1h of 30d: 14.4.
    """
    if not 0 < budget_fraction <= 1:
        raise ValueError("budget_fraction must be in (0, 1]")
    return budget_fraction * period_minutes / window_minutes


def workbook_policy(period_days: int = 30) -> list[BurnWindow]:
    """The Google SRE Workbook policy (ch. 5), with burns derived from budget fractions.

    page:   2% of budget in 1h  (short 5m)   -> 14.4x for a 30d period
    page:   5% of budget in 6h  (short 30m)  -> 6x
    ticket: 10% of budget in 3d (short 6h)   -> 1x
    """
    p = period_days * 24 * 60
    rows = [("page", 60, 5, 0.02), ("page", 360, 30, 0.05), ("ticket", 4320, 360, 0.10)]
    return [BurnWindow(sev, lw, sw, burn_for_budget(f, lw, p)) for sev, lw, sw, f in rows]


def burn_rate(error_ratio: float, objective: float) -> float:
    """How many times faster than 'exactly on budget' errors are arriving."""
    _check_objective(objective)
    return error_ratio / (1 - objective)


def time_to_exhaustion(error_ratio: float, objective: float, period_minutes: int) -> float:
    """Minutes until a full, unspent budget is gone at a constant error ratio."""
    _check_objective(objective)
    if error_ratio <= 0:
        return math.inf
    return period_minutes * (1 - objective) / error_ratio


def window_trip_time(error_ratio: float, objective: float, window: int, burn: float) -> float:
    """Minutes after a step to ``error_ratio`` (from 0) until a window's average crosses
    ``burn * (1 - objective)``.

    The trailing average after ``t <= window`` minutes is ``e * t / window``, so it trips
    at ``t = burn * (1 - objective) * window / e``. That is the SRE Workbook's
    "detection time". If ``e`` never exceeds the threshold, it never trips (inf).
    """
    _check_objective(objective)
    threshold = burn * (1 - objective)
    if error_ratio <= threshold:
        return math.inf
    return threshold * window / error_ratio


def detection_time(error_ratio: float, objective: float, row: BurnWindow) -> float:
    """An MWMBR row needs both windows over threshold, so it fires at the later one."""
    return max(
        window_trip_time(error_ratio, objective, row.long_minutes, row.burn),
        window_trip_time(error_ratio, objective, row.short_minutes, row.burn),
    )


def _check_objective(objective: float) -> None:
    if not 0 < objective < 1:
        raise ValueError("objective must be in (0, 1), e.g. 0.999")


# ---------------------------------------------------------------------------
# Prometheus rule generation
# ---------------------------------------------------------------------------


def prom_duration(minutes: int) -> str:
    """Render minutes as the largest exact Prometheus duration unit (5m, 6h, 3d)."""
    if minutes <= 0:
        raise ValueError("duration must be positive")
    for unit, size in (("d", 1440), ("h", 60)):
        if minutes % size == 0:
            return f"{minutes // size}{unit}"
    return f"{minutes}m"


def le_label(threshold: float) -> str:
    """Bucket label value as Prometheus 3 stores it.

    Prometheus 3 normalises classic-histogram ``le`` values to float form at scrape
    time (``1`` becomes ``1.0``), so ``le="1"`` silently matches nothing.
    Python's ``repr`` of a float produces the same form for typical boundaries.
    """
    return repr(float(threshold))


def fmt_num(x: float) -> str:
    """Short, exact-looking float literal for PromQL (avoids 0.014400000000000001)."""
    return f"{x:.10g}"


@dataclass
class SLOSpec:
    name: str
    objective: float
    error_query: str  # PromQL with $window, the rate of bad events
    total_query: str  # PromQL with $window, the rate of all events
    period_days: int = 30
    policy: list[BurnWindow] = field(default_factory=list)
    ratio_template: str = ""  # optional override; uses $window

    def __post_init__(self) -> None:
        _check_objective(self.objective)
        if not self.policy:
            self.policy = workbook_policy(self.period_days)
        for q in (self.error_query, self.total_query):
            if WINDOW_PLACEHOLDER not in q:
                raise ValueError(f"query must contain {WINDOW_PLACEHOLDER}: {q}")

    @property
    def budget(self) -> float:
        return 1 - self.objective

    def windows(self) -> list[int]:
        ws = {r.long_minutes for r in self.policy} | {r.short_minutes for r in self.policy}
        return sorted(ws)

    def ratio_expr(self, minutes: int) -> str:
        d = prom_duration(minutes)
        if self.ratio_template:
            return self.ratio_template.replace(WINDOW_PLACEHOLDER, d)
        err = self.error_query.replace(WINDOW_PLACEHOLDER, d)
        tot = self.total_query.replace(WINDOW_PLACEHOLDER, d)
        return f"({err})\n/\n({tot})"


def latency_slo(
    name: str,
    objective: float,
    metric: str,
    threshold_seconds: float,
    selector: str = "",
    period_days: int = 30,
) -> SLOSpec:
    """SLI = share of requests slower than ``threshold_seconds`` in a classic histogram.

    error ratio = 1 - rate(bucket{le=threshold}) / rate(count). The threshold must be an
    existing bucket boundary or the bucket selector returns nothing.
    """
    sel = f"{selector}," if selector else ""
    le = le_label(threshold_seconds)
    good = f'sum(rate({metric}_bucket{{{sel}le="{le}"}}[$window]))'
    total = f"sum(rate({metric}_count{{{selector}}}[$window]))"
    return SLOSpec(
        name=name,
        objective=objective,
        error_query=f"{total} - {good}",
        total_query=total,
        period_days=period_days,
        ratio_template=f"1 - (\n  {good}\n  /\n  {total}\n)",
    )


def record_name(minutes: int) -> str:
    return f"slo:sli_error:ratio_rate{prom_duration(minutes)}"


def rule_groups(spec: SLOSpec) -> dict:
    """Recording rules (one per distinct window) + one alert per severity."""
    sel = f'{{slo="{spec.name}"}}'
    recording = [
        {
            "record": record_name(w),
            "expr": spec.ratio_expr(w) + "\n",
            "labels": {"slo": spec.name},
        }
        for w in spec.windows()
    ]
    alerts = []
    for severity in dict.fromkeys(r.severity for r in spec.policy):
        rows = [r for r in spec.policy if r.severity == severity]
        clauses = []
        for r in rows:
            thr = fmt_num(r.burn * spec.budget)
            clauses.append(
                f"(\n  {record_name(r.long_minutes)}{sel} > {thr}\n"
                f"  and\n  {record_name(r.short_minutes)}{sel} > {thr}\n)"
            )
        windows = ", ".join(
            f"{prom_duration(r.long_minutes)}/{prom_duration(r.short_minutes)} @ {fmt_num(r.burn)}x"
            for r in rows
        )
        alerts.append(
            {
                "alert": "ErrorBudgetBurn",
                "expr": "\nor\n".join(clauses) + "\n",
                "labels": {"severity": severity, "slo": spec.name},
                "annotations": {
                    "summary": f"SLO {spec.name} is burning its error budget ({severity})",
                    "description": (
                        f"Objective {fmt_num(spec.objective * 100)}% over "
                        f"{spec.period_days}d. Windows: {windows}."
                    ),
                },
            }
        )
    return {
        "groups": [
            {"name": f"slo-{spec.name}-recording", "rules": recording},
            {"name": f"slo-{spec.name}-alerts", "rules": alerts},
        ]
    }


def to_yaml(obj: object, indent: int = 0) -> str:
    """Tiny YAML emitter for the subset we produce (dicts, lists, scalars).

    Multi-line strings become literal blocks (``|``), other strings are emitted
    double-quoted via JSON escaping, which YAML 1.2 parses identically.
    """
    pad = "  " * indent
    out: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.append(_yaml_entry(f"{pad}{k}:", v, indent))
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict) and item:
                first, *rest = to_yaml(item, indent + 1).splitlines(keepends=True)
                out.append(f"{pad}- {first.lstrip()}" + "".join(rest))
            else:
                out.append(_yaml_entry(f"{pad}-", item, indent))
    else:
        raise TypeError(f"top level must be dict or list, got {type(obj).__name__}")
    return "".join(out)


def _yaml_entry(prefix: str, v: object, indent: int) -> str:
    if isinstance(v, dict | list):
        if not v:
            return f"{prefix} {'{}' if isinstance(v, dict) else '[]'}\n"
        return f"{prefix}\n{to_yaml(v, indent + 1)}"
    return f"{prefix} {_yaml_scalar(v, indent + 1)}\n"


def _yaml_scalar(v: object, indent: int) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int | float):
        return fmt_num(v)
    if isinstance(v, str):
        if "\n" in v:
            lines = v.split("\n")
            chomp = "-"
            if v.endswith("\n"):
                lines, chomp = lines[:-1], ""
            pad = "  " * indent
            body = "\n".join(f"{pad}{line}" if line else "" for line in lines)
            return f"|{chomp}\n{body}"
        return json.dumps(v)
    raise TypeError(f"unsupported scalar {type(v).__name__}")


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Incident:
    name: str
    start: int  # minute
    duration: int  # minutes
    error_ratio: float

    @property
    def end(self) -> int:
        return self.start + self.duration


@dataclass
class Traffic:
    total: list[int]
    errors: list[int]

    def __post_init__(self) -> None:
        self.cum_t = [0]
        self.cum_e = [0]
        for t, e in zip(self.total, self.errors, strict=True):
            self.cum_t.append(self.cum_t[-1] + t)
            self.cum_e.append(self.cum_e[-1] + e)

    def __len__(self) -> int:
        return len(self.total)

    def ratio(self, t: int, window: int) -> float:
        """Traffic-weighted error ratio over minutes (t-window, t], like rate()/rate()."""
        lo = max(0, t + 1 - window)
        tot = self.cum_t[t + 1] - self.cum_t[lo]
        return (self.cum_e[t + 1] - self.cum_e[lo]) / tot if tot else 0.0


def _poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    if lam > 30:  # normal approximation is fine here and much faster
        return max(0, round(rng.gauss(lam, math.sqrt(lam))))
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def _binomial(rng: random.Random, n: int, p: float) -> int:
    """Binomial draw without random.binomialvariate (3.12+). Poisson for small p."""
    if p >= 1:
        return n
    if p <= 0.05:
        return min(n, _poisson(rng, n * p))
    sd = math.sqrt(n * p * (1 - p))
    return min(n, max(0, round(rng.gauss(n * p, sd))))


def make_traffic(
    minutes: int,
    incidents: Sequence[Incident],
    seed: int = 7,
    mean_rpm: float = 1000,
    diurnal: float = 0.6,
    background: float = 0.0002,
    blips_per_day: float = 1.0,
    blip_ratio: float = 0.25,
    noise: bool = True,
) -> Traffic:
    """Minute-level request/error counts.

    Traffic follows a daily sine (``mean_rpm * (1 ± diurnal)``), errors are binomial
    on top of a background ratio. Blips are 1–3 minute bursts at ``blip_ratio`` that
    spend a fraction of a percent of the budget each. That is what normal production
    noise looks like, and nobody should be paged for it.
    """
    rng = random.Random(seed)
    p = [background] * minutes
    for _ in range(round(blips_per_day * minutes / 1440)):
        s = rng.randrange(minutes)
        for m in range(s, min(minutes, s + rng.randint(1, 3))):
            p[m] = max(p[m], blip_ratio)
    for inc in incidents:
        for m in range(inc.start, min(minutes, inc.end)):
            p[m] = max(p[m], inc.error_ratio)
    total, errors = [], []
    for m in range(minutes):
        rpm = mean_rpm * (1 + diurnal * math.sin(2 * math.pi * m / 1440))
        n = max(1, round(rpm))
        total.append(n)
        errors.append(_binomial(rng, n, p[m]) if noise else round(n * p[m]))
    return Traffic(total, errors)


Strategy = Callable[[Traffic, int], bool]


def mwmbr(rows: Sequence[BurnWindow], objective: float) -> Strategy:
    budget = 1 - objective

    def firing(tr: Traffic, t: int) -> bool:
        return any(
            tr.ratio(t, r.long_minutes) > r.burn * budget
            and tr.ratio(t, r.short_minutes) > r.burn * budget
            for r in rows
        )

    return firing


def single_window(window: int, burn: float, objective: float) -> Strategy:
    thr = burn * (1 - objective)
    return lambda tr, t: tr.ratio(t, window) > thr


def episodes(tr: Traffic, strategy: Strategy) -> list[tuple[int, int]]:
    """Contiguous firing intervals [start, end) in minutes."""
    out, start = [], None
    for t in range(len(tr)):
        on = strategy(tr, t)
        if on and start is None:
            start = t
        elif not on and start is not None:
            out.append((start, t))
            start = None
    if start is not None:
        out.append((start, len(tr)))
    return out


@dataclass
class IncidentOutcome:
    detect_min: float  # minutes from incident start to first firing, inf if missed
    reset_min: float  # minutes the first alert kept firing after the incident ended
    refires: int = 0  # further episodes attributed to the same incident (flapping)


@dataclass
class StrategyReport:
    name: str
    outcomes: dict[str, IncidentOutcome]
    episodes: int
    false_episodes: int
    firing_minutes: int


def evaluate(
    tr: Traffic,
    strategy: Strategy,
    name: str,
    incidents: Sequence[Incident],
    attribution_minutes: int,
) -> StrategyReport:
    """Score a strategy against known incidents.

    An episode belongs to an incident if it overlaps the incident, or starts within
    ``attribution_minutes`` after it ends. Use the strategy's longest window: after
    that, the incident's errors have rolled out of every window, so a new alert is
    about something else. Anything unattributed is a false alarm.
    """
    eps = episodes(tr, strategy)
    used: set[int] = set()
    outcomes = {}
    for inc in incidents:
        mine = [
            i for i, (s, e) in enumerate(eps) if s < inc.end + attribution_minutes and e > inc.start
        ]
        used.update(mine)
        if not mine:
            outcomes[inc.name] = IncidentOutcome(math.inf, math.nan)
            continue
        first_start, first_end = eps[mine[0]]
        outcomes[inc.name] = IncidentOutcome(
            max(0, first_start - inc.start), max(0, first_end - inc.end), len(mine) - 1
        )
    return StrategyReport(
        name=name,
        outcomes=outcomes,
        episodes=len(eps),
        false_episodes=len(eps) - len(used),
        firing_minutes=sum(e - s for s, e in eps),
    )


def budget_spent(tr: Traffic, start: int, end: int, objective: float, period: int) -> float:
    """Share of the period's error budget consumed by errors in [start, end)."""
    allowed = (1 - objective) * tr.cum_t[-1] * period / len(tr)
    return (tr.cum_e[end] - tr.cum_e[start]) / allowed


DEMO_INCIDENTS = [
    Incident("full outage 8m", 3 * 1440 + 600, 8, 1.0),
    Incident("3% errors 2h", 8 * 1440 + 900, 120, 0.03),
    Incident("0.8% errors 10h", 13 * 1440 + 120, 600, 0.008),
    Incident("0.25% errors 36h", 18 * 1440, 2160, 0.0025),
    Incident("0.12% errors 3d", 24 * 1440, 4320, 0.0012),
]


def _fmt_minutes(m: float) -> str:
    if math.isinf(m):
        return "missed"
    if math.isnan(m):
        return "-"
    if m < 120:
        return f"{m:.0f}m"
    return f"{m / 60:.1f}h"


def run_simulation(objective: float = 0.999, seed: int = 7, days: int = 30) -> str:
    period = days * 1440
    policy = workbook_policy(days)
    tr = make_traffic(period, DEMO_INCIDENTS, seed=seed)
    page = [r for r in policy if r.severity == "page"]
    ticket = [r for r in policy if r.severity == "ticket"]
    strategies: list[tuple[str, Strategy, int]] = [
        ("naive: 5m ratio > SLO", single_window(5, 1, objective), 5),
        ("1h window > 14.4x", single_window(60, 14.4, objective), 60),
        ("MWMBR page", mwmbr(page, objective), max(r.long_minutes for r in page)),
        ("MWMBR ticket", mwmbr(ticket, objective), max(r.long_minutes for r in ticket)),
    ]
    reports = [evaluate(tr, s, n, DEMO_INCIDENTS, a) for n, s, a in strategies]

    lines = [
        f"objective {objective:.3%} over {days}d, seed={seed}, "
        f"{sum(tr.total):,} requests, {sum(tr.errors):,} errors "
        f"({budget_spent(tr, 0, len(tr), objective, period):.0%} of budget spent)",
        "background 0.02% errors, ~1 blip/day of 1-3 min at 25% errors, diurnal traffic",
        "",
        "Detection time (from incident start) / reset time (first alert still firing after",
        "the incident ended) (+N = re-fires attributed to the same incident)",
    ]
    w = 23
    head = f"{'incident':<20}{'budget':>8}" + "".join(f"{r.name:>{w}}" for r in reports)
    lines += [head, "-" * len(head)]
    for inc in DEMO_INCIDENTS:
        spent = budget_spent(tr, inc.start, inc.end, objective, period)
        cells = []
        for r in reports:
            o = r.outcomes[inc.name]
            if math.isinf(o.detect_min):
                cell = "missed"
            else:
                cell = f"{_fmt_minutes(o.detect_min)} / {_fmt_minutes(o.reset_min)}"
                cell += f" (+{o.refires})" if o.refires else ""
            cells.append(f"{cell:>{w}}")
        lines.append(f"{inc.name:<20}{spent:>8.1%}" + "".join(cells))
    lines.append("")
    lines.append(f"{'':<28}" + "".join(f"{r.name:>{w}}" for r in reports))
    lines.append(f"{'alert episodes':<28}" + "".join(f"{r.episodes:>{w}}" for r in reports))
    lines.append(
        f"{'false alarms (no incident)':<28}" + "".join(f"{r.false_episodes:>{w}}" for r in reports)
    )
    lines.append(
        f"{'total firing time':<28}"
        + "".join(f"{_fmt_minutes(r.firing_minutes):>{w}}" for r in reports)
    )
    return "\n".join(lines)


def detection_table(objective: float, days: int = 30) -> str:
    period = days * 1440
    policy = workbook_policy(days)
    ratios = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 1.0]
    lines = [
        f"objective {objective:.3%}, period {days}d, budget {1 - objective:.3%} of requests",
        "policy: "
        + "; ".join(
            f"{r.severity} {prom_duration(r.long_minutes)}/{prom_duration(r.short_minutes)}"
            f" > {fmt_num(r.burn)}x ({r.budget_fraction(period):.0%} budget)"
            for r in policy
        ),
        "",
        f"{'error ratio':>12}{'burn':>8}{'budget gone in':>16}{'page after':>12}"
        f"{'ticket after':>14}{'budget spent at page':>22}",
    ]
    for e in ratios:
        page = min(detection_time(e, objective, r) for r in policy if r.severity == "page")
        ticket = min(detection_time(e, objective, r) for r in policy if r.severity == "ticket")
        exhaust = time_to_exhaustion(e, objective, period)
        spent = "-" if math.isinf(page) else f"{page / exhaust:.2%}"
        lines.append(
            f"{e:>12.2%}{burn_rate(e, objective):>8.1f}{_fmt_minutes(exhaust):>16}"
            f"{_fmt_minutes(page):>12}{_fmt_minutes(ticket):>14}{spent:>22}"
        )
    return "\n".join(lines)


def budget_report(objective: float, days: int) -> str:
    period = days * 1440
    allowed = (1 - objective) * period
    return (
        f"objective {objective:.4%} over {days}d: error budget {1 - objective:.4%} of requests\n"
        f"= {allowed:.1f} minutes of full outage ({allowed / 60:.2f}h) if traffic is uniform"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("rules", help="emit Prometheus recording + alerting rules (YAML)")
    r.add_argument("--slo", required=True, help="SLO name, used as the slo label")
    r.add_argument("--objective", type=float, required=True)
    r.add_argument("--period-days", type=int, default=30)
    r.add_argument("--error-query", help="PromQL rate of bad events, with $window")
    r.add_argument("--total-query", help="PromQL rate of all events, with $window")
    r.add_argument("--latency-metric", help="classic histogram base name")
    r.add_argument("--threshold", type=float, help="latency threshold in seconds (a bucket le)")
    r.add_argument("--selector", default="", help='label matchers, e.g. model_name="llama"')

    t = sub.add_parser("table", help="closed-form detection times per error ratio")
    t.add_argument("--objective", type=float, default=0.999)
    t.add_argument("--period-days", type=int, default=30)

    s = sub.add_parser("simulate", help="30-day simulation: naive vs 1h vs MWMBR")
    s.add_argument("--objective", type=float, default=0.999)
    s.add_argument("--seed", type=int, default=7)

    b = sub.add_parser("budget", help="error budget for an objective")
    b.add_argument("--objective", type=float, required=True)
    b.add_argument("--period-days", type=int, default=30)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "rules":
        if args.latency_metric:
            if args.threshold is None:
                print("--latency-metric needs --threshold", file=sys.stderr)
                return 2
            spec = latency_slo(
                args.slo,
                args.objective,
                args.latency_metric,
                args.threshold,
                args.selector,
                args.period_days,
            )
        elif args.error_query and args.total_query:
            spec = SLOSpec(
                args.slo, args.objective, args.error_query, args.total_query, args.period_days
            )
        else:
            print("need --error-query and --total-query, or --latency-metric", file=sys.stderr)
            return 2
        sys.stdout.write(to_yaml(rule_groups(spec)))
    elif args.cmd == "table":
        print(detection_table(args.objective, args.period_days))
    elif args.cmd == "simulate":
        print(run_simulation(args.objective, args.seed))
    elif args.cmd == "budget":
        print(budget_report(args.objective, args.period_days))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
