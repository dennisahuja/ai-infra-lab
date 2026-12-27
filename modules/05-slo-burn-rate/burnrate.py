#!/usr/bin/env python3
"""Multi-window, multi-burn-rate SLO alerting for inference services.

Standard library only. Entry points:

* ``rules``: generate Prometheus recording + alerting rules for an availability SLI
  (error/total queries) or a latency SLI (a classic histogram and a threshold).
* ``table``: closed-form detection times, i.e. how long each alert takes to fire for a
  given error ratio, and how long until the whole error budget is gone.
* ``simulate``: a seeded 30-day minute-level traffic simulation with background
  noise, short blips and five real incidents. It compares a naive threshold, a single
  long window, and the multi-window multi-burn-rate (MWMBR) policy on detection
  time, reset time and false alarms.
* ``budget``: how much error budget / downtime an objective allows.
* ``rules --mode derived``: long windows computed from the 5m rate records
  (ratio of sums) instead of raw ``rate(...[3d])``; plus budget-remaining rules.
* ``derive``: measures exact vs ratio-of-sums vs avg-of-ratios (Sloth's period
  window) on the demo month: window error, budget remaining, alert outcomes.
* ``dashboard``: a Grafana dashboard JSON over the generated recording rules.

Examples::

    python burnrate.py rules --slo llm-gateway-availability --objective 0.999 \\
        --error-query 'sum(rate(llm_requests_total{code=~"5.."}[$window]))' \\
        --total-query 'sum(rate(llm_requests_total[$window]))'
    python burnrate.py rules --slo ttft-500ms --objective 0.99 \\
        --latency-metric vllm:time_to_first_token_seconds --threshold 0.5
    python burnrate.py table --objective 0.999
    python burnrate.py simulate --seed 7
    python burnrate.py derive --seed 7
    python burnrate.py dashboard > slo_dashboard.json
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
    # "exact": every window is rate(raw)[W]/rate(raw)[W].
    # "derived": windows longer than base are ratio-of-sums over the base rate records.
    mode: str = "exact"
    base_minutes: int = 5

    def __post_init__(self) -> None:
        _check_objective(self.objective)
        if not self.policy:
            self.policy = workbook_policy(self.period_days)
        for q in (self.error_query, self.total_query):
            if WINDOW_PLACEHOLDER not in q:
                raise ValueError(f"query must contain {WINDOW_PLACEHOLDER}: {q}")
        if self.mode not in ("exact", "derived"):
            raise ValueError("mode must be 'exact' or 'derived'")
        if self.base_minutes > min(self.windows()):
            raise ValueError("base window must not be longer than the shortest alert window")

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
    mode: str = "exact",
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
        mode=mode,
    )


def record_name(minutes: int) -> str:
    return f"slo:sli_error:ratio_rate{prom_duration(minutes)}"


def rate_record(kind: str, minutes: int) -> str:
    """Base-window event rates, ``slo:sli_error:rate5m`` / ``slo:sli_total:rate5m``."""
    return f"slo:sli_{kind}:rate{prom_duration(minutes)}"


OBJECTIVE_RECORD = "slo:objective:ratio"
BUDGET_RECORD = "slo:error_budget:remaining_ratio"


def derived_ratio_expr(spec: SLOSpec, minutes: int) -> str:
    """Long-window error ratio from the base rate records, weighted by traffic.

    ``sum_over_time(err_rate5m[W]) / sum_over_time(total_rate5m[W])`` is a ratio of
    sums, so each base interval counts in proportion to its traffic, like the exact
    ``rate(err[W]) / rate(total[W])``. Averaging the 5m *ratios* instead
    (``avg_over_time(ratio_rate5m[W])``) gives a quiet 3 a.m. interval the same weight
    as the daily peak. ``derived_report`` measures that bias.
    """
    sel = f'{{slo="{spec.name}"}}'
    d, b = prom_duration(minutes), spec.base_minutes
    return (
        f"sum_over_time({rate_record('error', b)}{sel}[{d}])\n/\n"
        f"sum_over_time({rate_record('total', b)}{sel}[{d}])"
    )


def rule_groups(spec: SLOSpec) -> dict:
    """Recording rules + one burn alert per severity + a budget-exhausted alert.

    Recording, in dependency order (Prometheus evaluates a group's rules in order,
    so later rules see this evaluation's results of earlier ones):

    * base-window error and total rates (inputs for derived windows and the budget);
    * one error ratio per alert window, exact or derived per ``spec.mode``;
    * the period-window ratio (always derived: an exact ``rate(...[30d])`` over raw
      counters is the most expensive query an SLO can ask for);
    * the objective as a series and the remaining error budget.
    """
    sel = f'{{slo="{spec.name}"}}'
    labels = {"slo": spec.name}
    b = spec.base_minutes

    def rec(name: str, expr: str) -> dict:
        return {"record": name, "expr": expr + "\n", "labels": dict(labels)}

    recording = [
        rec(
            rate_record("error", b), spec.error_query.replace(WINDOW_PLACEHOLDER, prom_duration(b))
        ),
        rec(
            rate_record("total", b), spec.total_query.replace(WINDOW_PLACEHOLDER, prom_duration(b))
        ),
    ]
    for w in spec.windows():
        exact = spec.mode == "exact" or w <= b
        recording.append(
            rec(record_name(w), spec.ratio_expr(w) if exact else derived_ratio_expr(spec, w))
        )
    period = spec.period_days * 1440
    recording += [
        rec(record_name(period), derived_ratio_expr(spec, period)),
        rec(OBJECTIVE_RECORD, f"vector({fmt_num(spec.objective)})"),
        # Not clamped: below 0 means the budget is overspent, and by how much.
        rec(BUDGET_RECORD, f"1 - {record_name(period)}{sel} / {fmt_num(spec.budget)}"),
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
    alerts.append(
        {
            "alert": "ErrorBudgetExhausted",
            "expr": f"{BUDGET_RECORD}{sel} <= 0\n",
            "for": "15m",
            "labels": {"severity": "ticket", "slo": spec.name},
            "annotations": {
                "summary": f"SLO {spec.name} has spent its {spec.period_days}d error budget",
                "description": (
                    "Budget remaining {{ $value | humanizePercentage }}. Error-budget "
                    "policy: freeze risky releases until it recovers."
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


# ---------------------------------------------------------------------------
# Grafana dashboard
# ---------------------------------------------------------------------------

DATASOURCE = {"type": "prometheus", "uid": "${datasource}"}
BURN_COLORS = ["yellow", "orange", "red", "dark-red"]


def _target(ref: str, expr: str, legend: str = "") -> dict:
    return {"refId": ref, "datasource": DATASOURCE, "expr": expr, "legendFormat": legend}


def _panel(pid: int, kind: str, title: str, grid: tuple[int, int, int, int], targets, **kw) -> dict:
    x, y, w, h = grid
    defaults = {"unit": kw.pop("unit", "short")}
    if "thresholds" in kw:
        defaults["thresholds"] = {"mode": "absolute", "steps": kw.pop("thresholds")}
    if "decimals" in kw:
        defaults["decimals"] = kw.pop("decimals")
    if "min" in kw:
        defaults["min"] = kw.pop("min")
    if kind == "timeseries":
        defaults["custom"] = {
            "drawStyle": "line",
            "lineWidth": 1,
            "fillOpacity": 0,
            "spanNulls": False,
            "thresholdsStyle": {"mode": kw.pop("threshold_style", "off")},
        }
        options = {
            "legend": {
                "showLegend": True,
                "displayMode": "table",
                "placement": "bottom",
                "calcs": ["max", "lastNotNull"],
            },
            "tooltip": {"mode": "multi", "sort": "desc"},
        }
    else:
        options = {
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            "colorMode": "value",
            "graphMode": "area",
            "textMode": "auto",
            "justifyMode": "auto",
            "orientation": "auto",
        }
    panel = {
        "id": pid,
        "type": kind,
        "title": title,
        "description": kw.pop("description", ""),
        "datasource": DATASOURCE,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": targets,
        "fieldConfig": {"defaults": defaults, "overrides": []},
        "options": options,
    }
    if kw:
        raise TypeError(f"unknown panel options: {sorted(kw)}")
    return panel


def dashboard(period_days: int = 30, policy: Sequence[BurnWindow] | None = None) -> dict:
    """Grafana dashboard JSON over the generated recording rules.

    It reads only ``slo:*`` records, never raw metrics, so it works for any SLO built
    by ``rule_groups`` (availability or latency, exact or derived) and stays cheap: one
    series per SLO per panel query. ``$slo`` is populated from ``slo:objective:ratio``.
    Burn rate is computed per SLO as ``ratio / on(slo) (1 - objective)``, so SLOs with
    different objectives share the same panels and the same burn thresholds.
    """
    policy = list(policy or workbook_policy(period_days))
    period = period_days * 1440
    windows = sorted({r.long_minutes for r in policy} | {r.short_minutes for r in policy})
    sel = '{slo="$slo"}'
    budget = f"(1 - {OBJECTIVE_RECORD}{sel})"
    pd = prom_duration(period)
    burns = sorted({r.burn for r in policy})
    burn_steps = [{"color": "green", "value": None}] + [
        {"color": BURN_COLORS[min(i, len(BURN_COLORS) - 1)], "value": round(b, 6)}
        for i, b in enumerate(burns)
    ]
    rows = ", ".join(
        f"{r.severity} {prom_duration(r.long_minutes)}/{prom_duration(r.short_minutes)}"
        f" > {fmt_num(r.burn)}x"
        for r in policy
    )
    firing = 'ALERTS{alertname=~"ErrorBudget.*", alertstate="firing", slo="$slo"}'
    panels = [
        _panel(
            1,
            "stat",
            f"Error budget remaining ({pd})",
            (0, 0, 6, 5),
            [_target("A", f"{BUDGET_RECORD}{sel}")],
            unit="percentunit",
            decimals=1,
            thresholds=[
                {"color": "red", "value": None},
                {"color": "orange", "value": 0},
                {"color": "green", "value": 0.25},
            ],
            description="1 - error ratio over the period / (1 - objective). Below 0 = overspent.",
        ),
        _panel(
            2,
            "stat",
            f"SLI ({pd})",
            (6, 0, 6, 5),
            [_target("A", f"1 - {record_name(period)}{sel}")],
            unit="percentunit",
            decimals=3,
        ),
        _panel(
            3,
            "stat",
            "Objective",
            (12, 0, 6, 5),
            [_target("A", f"{OBJECTIVE_RECORD}{sel}")],
            unit="percentunit",
            decimals=3,
        ),
        _panel(
            4,
            "stat",
            "Error-budget alerts firing",
            (18, 0, 6, 5),
            [_target("A", f"count({firing}) or vector(0)")],
            thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 1}],
        ),
        _panel(
            5,
            "timeseries",
            "Burn rate by window",
            (0, 5, 24, 9),
            [
                _target(
                    chr(ord("A") + i),
                    f"{record_name(w)}{sel} / on(slo) {budget}",
                    prom_duration(w),
                )
                for i, w in enumerate(windows)
            ],
            min=0,
            thresholds=burn_steps,
            threshold_style="line",
            description=f"1 = on budget. Threshold lines are the policy burns: {rows}.",
        ),
        _panel(
            6,
            "timeseries",
            f"Error budget remaining ({pd}) over time",
            (0, 14, 12, 8),
            [_target("A", f"{BUDGET_RECORD}{sel}", "remaining")],
            unit="percentunit",
            thresholds=[{"color": "red", "value": None}, {"color": "green", "value": 0}],
            threshold_style="line",
        ),
        _panel(
            7,
            "timeseries",
            "Error ratio vs budget",
            (12, 14, 12, 8),
            [
                _target("A", f"{record_name(windows[0])}{sel}", prom_duration(windows[0])),
                _target("B", f"{record_name(60)}{sel}", "1h"),
                _target("C", budget, "budget (burn 1)"),
            ],
            unit="percentunit",
            min=0,
        ),
        _panel(
            8,
            "timeseries",
            "Alert state",
            (0, 22, 24, 6),
            [_target("A", firing, "{{alertname}} {{severity}}")],
            min=0,
        ),
    ]
    if 60 not in windows:  # policy without a 1h window: plot the long page window instead
        long0 = min(r.long_minutes for r in policy)
        panels[6]["targets"][1] = _target("B", f"{record_name(long0)}{sel}", prom_duration(long0))
    return {
        "title": "SLO error budgets",
        "uid": "slo-burn-rate",
        "tags": ["slo", "ai-infra-lab"],
        "timezone": "browser",
        "editable": True,
        "schemaVersion": 39,
        "version": 1,
        "refresh": "1m",
        "time": {"from": "now-7d", "to": "now"},
        "templating": {
            "list": [
                {
                    "name": "datasource",
                    "label": "Prometheus",
                    "type": "datasource",
                    "query": "prometheus",
                    "current": {},
                    "hide": 0,
                },
                {
                    "name": "slo",
                    "label": "SLO",
                    "type": "query",
                    "datasource": DATASOURCE,
                    "query": f"label_values({OBJECTIVE_RECORD}, slo)",
                    "definition": f"label_values({OBJECTIVE_RECORD}, slo)",
                    "refresh": 2,
                    "sort": 1,
                    "current": {},
                    "hide": 0,
                },
            ]
        },
        "annotations": {"list": []},
        "panels": panels,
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

    def _base(self, base: int) -> tuple[list[float], list[float], list[float]]:
        """Prefix sums of the per-minute base-window error/total counts and ratios.

        Minute ``s`` holds the trailing ``base``-minute counts, which is what a
        ``rate(x[5m])`` recording rule evaluated every minute stores (up to the
        constant 1/base, which cancels in every ratio below).
        """
        cache = self.__dict__.setdefault("_base_cache", {})
        if base not in cache:
            pe, pt, pr = [0.0], [0.0], [0.0]
            for s in range(len(self)):
                lo = max(0, s + 1 - base)
                e = self.cum_e[s + 1] - self.cum_e[lo]
                t = self.cum_t[s + 1] - self.cum_t[lo]
                pe.append(pe[-1] + e)
                pt.append(pt[-1] + t)
                pr.append(pr[-1] + (e / t if t else 0.0))
            cache[base] = (pe, pt, pr)
        return cache[base]

    def derived_ratio(self, t: int, window: int, base: int = 5) -> float:
        """Ratio of sums over the base records: ``sum_over_time(err5m[W]) /
        sum_over_time(tot5m[W])``. Traffic-weighted, smeared by one base window."""
        if window <= base:
            return self.ratio(t, window)
        pe, pt, _ = self._base(base)
        lo = max(0, t + 1 - window)
        tot = pt[t + 1] - pt[lo]
        return (pe[t + 1] - pe[lo]) / tot if tot else 0.0

    def avg_ratio(self, t: int, window: int, base: int = 5) -> float:
        """Mean of the base ratios: ``avg_over_time(ratio_rate5m[W])``, i.e. Sloth's
        ``sum_over_time / count_over_time`` period window. Every base interval
        counts the same, whatever its traffic."""
        if window <= base:
            return self.ratio(t, window)
        _, _, pr = self._base(base)
        lo = max(0, t + 1 - window)
        return (pr[t + 1] - pr[lo]) / (t + 1 - lo)

    def window_ratio(self, method: str, t: int, window: int) -> float:
        if method == "exact":
            return self.ratio(t, window)
        if method == "sum":
            return self.derived_ratio(t, window)
        if method == "avg":
            return self.avg_ratio(t, window)
        raise ValueError(f"unknown method {method!r}")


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


def mwmbr(rows: Sequence[BurnWindow], objective: float, method: str = "exact") -> Strategy:
    """MWMBR alert. ``method`` picks how windows are computed: ``exact`` (raw rate
    over the whole window), ``sum`` (ratio of sums of 5m rates, this module's derived
    mode) or ``avg`` (mean of 5m ratios)."""
    budget = 1 - objective

    def firing(tr: Traffic, t: int) -> bool:
        return any(
            tr.window_ratio(method, t, r.long_minutes) > r.burn * budget
            and tr.window_ratio(method, t, r.short_minutes) > r.burn * budget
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


METHODS = {"exact": "exact", "sum": "ratio of sums", "avg": "avg of ratios"}


def samples_read(window_minutes: int, series: int, interval_seconds: float) -> int:
    """Samples a range query touches per evaluation: series x points in the window.
    ``rate()`` and ``sum_over_time()`` both iterate every sample in the range."""
    return round(series * window_minutes * 60 / interval_seconds)


def _quantile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def derived_report(objective: float = 0.999, seed: int = 7, days: int = 30) -> str:
    """Exact vs derived (ratio of sums) vs Sloth-style avg of ratios, measured.

    1. Per-window error against the exact ratio, in burn-rate units, over the demo
       month (every minute with a full window).
    2. The period window: error budget remaining at the end of the month.
    3. MWMBR outcomes on the five demo incidents with each method.
    4. Diurnal placement: one incident at the daily traffic peak vs the trough.
    5. Query cost per evaluation for an illustrative cardinality.
    """
    period = days * 1440
    budget = 1 - objective
    policy = workbook_policy(days)
    tr = make_traffic(period, DEMO_INCIDENTS, seed=seed)
    windows = sorted({r.long_minutes for r in policy} | {r.short_minutes for r in policy})
    lines = [
        f"objective {objective:.3%} over {days}d, seed={seed}, demo traffic (diurnal +-60%)",
        "base window 5m, evaluated every minute; errors in burn-rate units (ratio / budget)",
        "",
        "1) |window ratio - exact| / budget, every minute with a full window",
        f"{'window':>8}  {'ratio of sums: p50':>19}{'p99':>8}{'max':>8}"
        f"  {'avg of ratios: p50':>19}{'p99':>8}{'max':>8}",
    ]
    for w in windows[1:]:
        cells = []
        for m in ("sum", "avg"):
            d = [
                abs(tr.window_ratio(m, t, w) - tr.ratio(t, w)) / budget
                for t in range(w - 1, period)
            ]
            cells.append(f"{_quantile(d, 0.5):>19.4f}{_quantile(d, 0.99):>8.3f}{max(d):>8.2f}")
        lines.append(f"{prom_duration(w):>8}  " + "  ".join(cells))

    lines += ["", f"2) error budget remaining at the end of the {days}d period"]
    for m, label in METHODS.items():
        rem = 1 - tr.window_ratio(m, period - 1, period) / budget
        lines.append(f"   {label:<15}{rem:>9.2%}")

    page = [r for r in policy if r.severity == "page"]
    ticket = [r for r in policy if r.severity == "ticket"]
    lines += [
        "",
        "3) MWMBR on the demo incidents: detection / reset (+re-fires), per method",
    ]
    w = 18
    for sev, rows in (("page", page), ("ticket", ticket)):
        att = max(r.long_minutes for r in rows)
        reps = {m: evaluate(tr, mwmbr(rows, objective, m), m, DEMO_INCIDENTS, att) for m in METHODS}
        head = f"{sev:<20}" + "".join(f"{lab:>{w}}" for lab in METHODS.values())
        lines += [head, "-" * len(head)]
        for inc in DEMO_INCIDENTS:
            cells = []
            for m in METHODS:
                o = reps[m].outcomes[inc.name]
                if math.isinf(o.detect_min):
                    cell = "missed"
                else:
                    cell = f"{_fmt_minutes(o.detect_min)} / {_fmt_minutes(o.reset_min)}"
                    cell += f" (+{o.refires})" if o.refires else ""
                cells.append(f"{cell:>{w}}")
            lines.append(f"{inc.name:<20}" + "".join(cells))
        lines.append(
            f"{'episodes / false':<20}"
            + "".join(f"{f'{r.episodes} / {r.false_episodes}':>{w}}" for r in reps.values())
        )
        lines.append("")

    lines += [
        "4) same incident at the daily traffic peak (1.6x mean) vs trough (0.4x),",
        "   no noise, 0.02% background: page detection time per method",
        f"{'incident':<16}{'at':>8}{'budget':>9}"
        + "".join(f"{lab:>16}" for lab in METHODS.values()),
    ]
    for name, ratio, dur in (("2% for 1h", 0.02, 60), ("1% for 4h", 0.01, 240)):
        for where, mid in (("peak", 360), ("trough", 1080)):
            inc = Incident(name, 2 * 1440 + mid - dur // 2, dur, ratio)
            t2 = make_traffic(7 * 1440, [inc], blips_per_day=0, noise=False)
            spent = budget_spent(t2, inc.start, inc.end, objective, period)
            cells = [
                _fmt_minutes(
                    evaluate(t2, mwmbr(page, objective, m), m, [inc], 360).outcomes[name].detect_min
                )
                for m in METHODS
            ]
            lines.append(f"{name:<16}{where:>8}{spent:>9.2%}" + "".join(f"{c:>16}" for c in cells))

    series, scrape, ev = 500, 15, 60
    lines += [
        "",
        f"5) samples read per evaluation, assuming {series} raw counter series per SLO",
        f"   (codes x pods x models), {scrape}s scrape, {ev}s rule evaluation",
        f"{'window':>8}{'exact (raw)':>14}{'derived (2 records)':>21}{'ratio':>8}",
    ]
    for wm in (360, 4320, period):
        raw = samples_read(wm, series, scrape)
        der = samples_read(wm, 2, ev)
        lines.append(f"{prom_duration(wm):>8}{raw:>14,}{der:>21,}{raw / der:>7.0f}x")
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
    r.add_argument(
        "--mode",
        choices=("exact", "derived"),
        default="exact",
        help="derived: long windows from the 5m rate records (ratio of sums)",
    )

    g = sub.add_parser("dashboard", help="emit a Grafana dashboard JSON over the SLO records")
    g.add_argument("--period-days", type=int, default=30)

    d = sub.add_parser("derive", help="measure exact vs derived vs avg-of-ratios windows")
    d.add_argument("--objective", type=float, default=0.999)
    d.add_argument("--seed", type=int, default=7)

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
                args.mode,
            )
        elif args.error_query and args.total_query:
            spec = SLOSpec(
                args.slo,
                args.objective,
                args.error_query,
                args.total_query,
                args.period_days,
                mode=args.mode,
            )
        else:
            print("need --error-query and --total-query, or --latency-metric", file=sys.stderr)
            return 2
        sys.stdout.write(to_yaml(rule_groups(spec)))
    elif args.cmd == "dashboard":
        print(json.dumps(dashboard(args.period_days), indent=2))
    elif args.cmd == "derive":
        print(derived_report(args.objective, args.seed))
    elif args.cmd == "table":
        print(detection_table(args.objective, args.period_days))
    elif args.cmd == "simulate":
        print(run_simulation(args.objective, args.seed))
    elif args.cmd == "budget":
        print(budget_report(args.objective, args.period_days))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
