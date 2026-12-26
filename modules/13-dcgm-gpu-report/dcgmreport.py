"""Turn DCGM exporter metrics into a GPU utilisation and waste report.

Reads dcgm-exporter samples (Prometheus text exposition snapshots, a Prometheus
``query_range`` JSON dump, or a live Prometheus), normalises the two metric
schemas (pre-4.9 names in % and MiB, 4.9+ names in ratios and bytes), integrates
them over time with explicit handling of scrape gaps, and attributes GPU-hours to
pods: busy, idle-while-allocated, memory-hoarding, unallocated, unknown.

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import NamedTuple

MIB = 1024 * 1024

# ----------------------------------------------------------------------------- schema


@dataclass(frozen=True)
class Field:
    """One DCGM measurement under its 4.9+ name and its pre-4.9 name.

    ``old_op`` converts a legacy value to the new unit: ("/", 100) for % -> ratio,
    ("*", 1048576) for MiB -> bytes. Division by 100 (not * 0.01) keeps 80 % ->
    0.8 bit-exact, in Python and in PromQL.
    """

    canonical: str
    new: str
    old: str
    old_op: tuple[str, int] | None
    unit: str


FIELDS: tuple[Field, ...] = (
    Field("gpu_util", "DCGM_FI_DEV_GPU_UTIL_RATIO", "DCGM_FI_DEV_GPU_UTIL", ("/", 100), "ratio"),
    Field(
        "gr_active",
        "DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO",
        "DCGM_FI_PROF_GR_ENGINE_ACTIVE",
        None,
        "ratio",
    ),
    Field("sm_active", "DCGM_FI_PROF_SM_UTIL_RATIO", "DCGM_FI_PROF_SM_ACTIVE", None, "ratio"),
    Field(
        "tensor_active",
        "DCGM_FI_PROF_TENSOR_UTIL_RATIO",
        "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE",
        None,
        "ratio",
    ),
    Field("fb_used", "DCGM_FI_DEV_FB_USED_BYTES", "DCGM_FI_DEV_FB_USED", ("*", MIB), "bytes"),
    Field("fb_free", "DCGM_FI_DEV_FB_FREE_BYTES", "DCGM_FI_DEV_FB_FREE", ("*", MIB), "bytes"),
    Field(
        "fb_reserved",
        "DCGM_FI_DEV_FB_RESERVED_BYTES",
        "DCGM_FI_DEV_FB_RESERVED",
        ("*", MIB),
        "bytes",
    ),
    Field(
        "fb_capacity",
        "DCGM_FI_DEV_FB_CAPACITY_BYTES",
        "DCGM_FI_DEV_FB_TOTAL",
        ("*", MIB),
        "bytes",
    ),
    Field("power", "DCGM_FI_DEV_BOARD_POWER_WATTS", "DCGM_FI_DEV_POWER_USAGE", None, "watts"),
    Field("xid", "DCGM_FI_DEV_XID_ERROR", "DCGM_FI_DEV_XID_ERRORS", None, "code"),
)
FIELD_BY_CANON = {f.canonical: f for f in FIELDS}
UTIL_KEYS = ("gpu_util", "gr_active", "sm_active", "tensor_active")

# name -> (canonical, op, schema)
_BY_NAME: dict[str, tuple[str, tuple[str, int] | None, str]] = {}
for _f in FIELDS:
    _BY_NAME[_f.new] = (_f.canonical, None, "new")
    _BY_NAME[_f.old] = (_f.canonical, _f.old_op, "legacy")

DEFAULT_EXPORTER_POD = re.compile(r"dcgm-exporter")
PROM_MAX_POINTS = 11_000  # Prometheus rejects query_range with more points per series


class Sample(NamedTuple):
    name: str
    labels: dict[str, str]
    value: float
    ts: float  # unix seconds


# ----------------------------------------------------------------------------- parsing


def _split_series(line: str) -> tuple[str, dict[str, str], str]:
    n, i = len(line), 0
    while i < n and line[i] not in "{ \t":
        i += 1
    name = line[:i]
    if not name:
        raise ValueError("missing metric name")
    labels: dict[str, str] = {}
    if i < n and line[i] == "{":
        i += 1
        while True:
            while i < n and line[i] in " \t,":
                i += 1
            if i >= n:
                raise ValueError("unterminated label set")
            if line[i] == "}":
                i += 1
                break
            eq = line.find("=", i)
            if eq < 0:
                raise ValueError("label without '='")
            key = line[i:eq].strip()
            i = eq + 1
            if i >= n or line[i] != '"':
                raise ValueError(f"value of label {key!r} must be quoted")
            i += 1
            buf: list[str] = []
            while True:
                if i >= n:
                    raise ValueError("unterminated label value")
                c = line[i]
                if c == "\\" and i + 1 < n:
                    nxt = line[i + 1]
                    buf.append({"n": "\n", "\\": "\\", '"': '"'}.get(nxt, "\\" + nxt))
                    i += 2
                elif c == '"':
                    i += 1
                    break
                else:
                    buf.append(c)
                    i += 1
            labels[key] = "".join(buf)
    return name, labels, line[i:]


def parse_exposition(text: str, default_ts: float | None = None) -> list[Sample]:
    """Parse Prometheus text exposition format (what dcgm-exporter serves on /metrics).

    Exporters normally omit timestamps; pass the scrape time as ``default_ts``.
    """
    out: list[Sample] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            name, labels, rest = _split_series(line)
            parts = rest.split()
            if not 1 <= len(parts) <= 2:
                raise ValueError("expected '<value> [timestamp_ms]'")
            value = float(parts[0])
            if len(parts) == 2:
                ts = int(parts[1]) / 1000.0
            elif default_ts is None:
                raise ValueError("sample has no timestamp and no default_ts was given")
            else:
                ts = default_ts
        except ValueError as e:
            raise ValueError(f"line {lineno}: {e}: {raw!r}") from None
        out.append(Sample(name, labels, value, ts))
    return out


def _escape(v: str) -> str:
    return v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def render_exposition(samples: list[Sample], with_ts: bool = True) -> str:
    lines = []
    for s in samples:
        lab = ",".join(f'{k}="{_escape(v)}"' for k, v in sorted(s.labels.items()))
        ts = f" {round(s.ts * 1000)}" if with_ts else ""
        lines.append(f"{s.name}{{{lab}}} {s.value!r}{ts}")
    return "\n".join(lines) + "\n"


def parse_query_range(doc: dict) -> list[Sample]:
    """Parse a Prometheus /api/v1/query_range response (resultType=matrix)."""
    if doc.get("status") != "success":
        raise ValueError(f"Prometheus error: {doc.get('errorType')}: {doc.get('error')}")
    data = doc.get("data", {})
    if data.get("resultType") != "matrix":
        raise ValueError(f"expected a matrix result, got {data.get('resultType')!r}")
    out: list[Sample] = []
    for series in data.get("result", []):
        labels = dict(series["metric"])
        name = labels.pop("__name__", None)
        if name is None:
            raise ValueError("series without __name__: query raw metrics, not an expression")
        for ts, v in series.get("values", []):
            out.append(Sample(name, labels, float(v), float(ts)))
    return out


def dcgm_selector() -> str:
    names = sorted(n for f in FIELDS for n in (f.new, f.old))
    return '{__name__=~"' + "|".join(names) + '"}'


def fetch_prometheus(
    base_url: str, start: float, end: float, step: float, timeout: float = 60.0
) -> list[Sample]:
    """Pull every DCGM field this report understands, under both schemas, in one query."""
    if end <= start or step <= 0:
        raise ValueError("need start < end and step > 0")
    points = int((end - start) / step) + 1
    if points > PROM_MAX_POINTS:
        raise ValueError(
            f"{points} points per series exceeds Prometheus' {PROM_MAX_POINTS} limit; "
            "raise --step or split the window"
        )
    qs = urllib.parse.urlencode(
        {"query": dcgm_selector(), "start": start, "end": end, "step": step}
    )
    url = base_url.rstrip("/") + "/api/v1/query_range?" + qs
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - user-given URL
        return parse_query_range(json.load(resp))


# ----------------------------------------------------------------------------- normalise


def owner_of(labels: dict[str, str], exporter_pod: re.Pattern = DEFAULT_EXPORTER_POD) -> str | None:
    """The pod a GPU is allocated to, or None.

    * ``exported_pod`` wins: when Prometheus scrapes without honor_labels, the
      exporter's own pod/namespace labels clash with the target labels and the
      workload's move to ``exported_*``.
    * A pod matching ``exporter_pod`` is the exporter itself (target labels on a
      GPU no workload holds), not an allocation.
    """
    if labels.get("exported_pod"):
        ns, pod = labels.get("exported_namespace", ""), labels["exported_pod"]
    else:
        ns, pod = labels.get("namespace", ""), labels.get("pod", "")
    if not pod or exporter_pod.search(pod):
        return None
    return f"{ns}/{pod}"


def gpu_key(labels: dict[str, str]) -> str:
    uuid = labels.get("UUID") or labels.get("uuid")
    if not uuid:
        host = labels.get("hostname") or labels.get("Hostname") or labels.get("instance", "?")
        uuid = f"{host}:gpu{labels.get('gpu', '?')}"
    gi = labels.get("GPU_I_ID")
    return f"{uuid}/mig{gi}" if gi else uuid


def _apply(op: tuple[str, int] | None, v: float) -> float:
    if op is None:
        return v
    return v / op[1] if op[0] == "/" else v * op[1]


@dataclass
class GpuSeries:
    key: str
    model: str = ""
    host: str = ""
    schemas: set[str] = field(default_factory=set)
    # ts -> owner (None = no pod) -> canonical -> value (new units)
    rows: dict[float, dict[str | None, dict[str, float]]] = field(default_factory=dict)


def normalise(
    samples: list[Sample],
    exporter_pod: re.Pattern = DEFAULT_EXPORTER_POD,
    convert_units: bool = True,
) -> dict[str, GpuSeries]:
    """Group samples by GPU and timestamp under canonical names and 4.9+ units.

    When both schemas report the same field for the same GPU, pod and timestamp,
    the 4.9+ name wins regardless of input order. ``convert_units=False`` exists
    only to demonstrate what reading legacy values as new units does.
    """
    fleet: dict[str, GpuSeries] = {}
    rank: dict[tuple, int] = {}
    for s in samples:
        meta = _BY_NAME.get(s.name)
        if meta is None or math.isnan(s.value):
            continue
        canon, op, schema = meta
        key = gpu_key(s.labels)
        g = fleet.get(key)
        if g is None:
            g = fleet[key] = GpuSeries(key)
        g.model = g.model or s.labels.get("modelName", "")
        g.host = g.host or s.labels.get("hostname") or s.labels.get("Hostname", "")
        g.schemas.add(schema)
        owner = owner_of(s.labels, exporter_pod)
        r = 1 if schema == "new" else 0
        pk = (key, s.ts, owner, canon)
        if rank.get(pk, -1) > r:
            continue
        rank[pk] = r
        value = _apply(op, s.value) if convert_units else s.value
        g.rows.setdefault(s.ts, {}).setdefault(owner, {})[canon] = value
    return fleet


# ----------------------------------------------------------------------------- integrate


@dataclass
class Interval:
    gpu: str
    owner: str | None
    start: float
    dt: float  # seconds
    share: float  # fraction of the GPU (time-slicing splits it)
    v: dict[str, float]


GAP_POLICIES = ("unknown", "hold", "idle")


def intervals(
    g: GpuSeries, max_gap: float = 300.0, gap_policy: str = "unknown", step: float | None = None
) -> tuple[list[Interval], float]:
    """Sample-and-hold integration with explicit gap handling.

    Each sample covers the time until the next one. When the next sample is more
    than ``max_gap`` away (exporter restart, scrape failure, node down) the sample
    only covers one nominal step and the rest of the gap is:

    * ``unknown`` (default): reported as no-data GPU-hours, attributed to nobody
    * ``hold``: filled with the last value, which is what a long lookback does
    * ``idle``: filled with zero utilisation, which is what ``or vector(0)`` does

    Returns (intervals, no_data_seconds).
    """
    if gap_policy not in GAP_POLICIES:
        raise ValueError(f"gap_policy must be one of {GAP_POLICIES}")
    ts = sorted(g.rows)
    if not ts:
        return [], 0.0
    if step is None:
        diffs = [b - a for a, b in zip(ts, ts[1:], strict=False)]
        step = statistics.median(diffs) if diffs else 60.0
    out: list[Interval] = []
    no_data = 0.0
    for i, t in enumerate(ts):
        span = ts[i + 1] - t if i + 1 < len(ts) else step
        dt, rest = span, 0.0
        if span > max_gap and gap_policy != "hold":
            dt = min(step, span)
            rest = span - dt
        rows = g.rows[t]
        owners = [o for o in rows if o is not None]
        gpu_wide = rows.get(None, {})
        entries = [(o, {**gpu_wide, **rows[o]}) for o in owners] or [(None, dict(gpu_wide))]
        share = 1.0 / len(entries)
        for o, v in entries:
            out.append(Interval(g.key, o, t, dt, share, v))
            if rest and gap_policy == "idle":
                zeroed = {k: (0.0 if k in UTIL_KEYS else x) for k, x in v.items()}
                out.append(Interval(g.key, o, t + dt, rest, share, zeroed))
        if rest and gap_policy == "unknown":
            no_data += rest
    return out, no_data


def busy_of(v: dict[str, float]) -> float | None:
    """Graphics-engine activity, falling back to GPU_UTIL. Clamped: time-sliced pods can sum > 1."""
    b = v.get("gr_active", v.get("gpu_util"))
    return None if b is None else min(max(b, 0.0), 1.0)


def capacity_of(v: dict[str, float]) -> float | None:
    if v.get("fb_capacity"):
        return v["fb_capacity"]
    if "fb_used" in v and "fb_free" in v:
        return v["fb_used"] + v["fb_free"] + v.get("fb_reserved", 0.0)
    return None


# ----------------------------------------------------------------------------- report


@dataclass
class Usage:
    owner: str
    gpus: set[str] = field(default_factory=set)
    alloc_h: float = 0.0
    idle_h: float = 0.0
    hoard_h: float = 0.0
    energy_kwh: float = 0.0
    sums: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    cov: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    longest_idle_h: float = 0.0
    longest_idle_gpu: str = ""

    def mean(self, canon: str) -> float | None:
        c = self.cov.get(canon, 0.0)
        return self.sums[canon] / c if c > 0 else None

    def coverage(self, canon: str) -> float:
        return self.cov.get(canon, 0.0) / self.alloc_h if self.alloc_h else 0.0


@dataclass
class Finding:
    kind: str
    severity: str  # high | medium | info
    subject: str
    message: str
    cost: float | None = None


@dataclass
class Config:
    idle_threshold: float = 0.05
    hoard_fraction: float = 0.5
    idle_min_hours: float = 1.0
    inflated_util: float = 0.5
    inflated_sm: float = 0.25
    gap_fraction: float = 0.01
    max_gap: float = 300.0
    gap_policy: str = "unknown"
    gpu_hour_price: float | None = None


@dataclass
class Report:
    cfg: Config
    start: float
    end: float
    gpus: int
    observed_h: float
    no_data_h: float
    owners: dict[str, Usage]
    unallocated: Usage
    allocated: Usage  # fleet-wide totals over allocated time
    schemas: dict[str, int]
    findings: list[Finding]

    @property
    def window_h(self) -> float:
        return (self.end - self.start) / 3600


UNALLOCATED = "<unallocated>"


def _price(cfg: Config, hours: float) -> float | None:
    return None if cfg.gpu_hour_price is None else hours * cfg.gpu_hour_price


def build_report(fleet: dict[str, GpuSeries], cfg: Config | None = None) -> Report:
    cfg = cfg or Config()
    owners: dict[str, Usage] = {}
    unalloc = Usage(UNALLOCATED)
    total = Usage("<allocated>")
    findings: list[Finding] = []
    no_data_total = observed = 0.0
    start, end = math.inf, -math.inf
    schemas = {"new": 0, "legacy": 0, "mixed": 0}
    no_sm: list[str] = []

    for g in sorted(fleet.values(), key=lambda g: g.key):
        kind = "mixed" if len(g.schemas) > 1 else next(iter(g.schemas))
        schemas[kind] += 1
        ivs, no_data = intervals(g, cfg.max_gap, cfg.gap_policy)
        if not ivs:
            continue
        g_start, g_end = ivs[0].start, max(iv.start + iv.dt for iv in ivs)
        start, end = min(start, g_start), max(end, g_end)
        span_h = (g_end - g_start) / 3600
        no_data_total += no_data
        observed += span_h
        if no_data / 3600 > cfg.gap_fraction * span_h:
            findings.append(
                Finding(
                    "DATA_GAP",
                    "medium",
                    g.key,
                    f"no samples for {no_data / 3600:.2f} h of {span_h:.1f} h (exporter restart "
                    "or scrape failure); counted as unknown, not as idle",
                )
            )
        seen_sm = False
        runs: dict[str | None, tuple[float, float]] = {}  # owner -> (run_h, end_ts)
        for iv in ivs:
            h = iv.dt * iv.share / 3600
            u = unalloc if iv.owner is None else owners.setdefault(iv.owner, Usage(iv.owner))
            u.gpus.add(g.key)
            u.alloc_h += h
            accs = [u] if iv.owner is None else [u, total]
            if iv.owner is not None:
                total.alloc_h += h
            for canon in UTIL_KEYS:
                if canon in iv.v:
                    for a in accs:
                        a.sums[canon] += iv.v[canon] * h
                        a.cov[canon] += h
            seen_sm = seen_sm or "sm_active" in iv.v
            if "power" in iv.v:
                u.energy_kwh += iv.v["power"] * h / 1000
            b = busy_of(iv.v)
            idle = b is not None and b < cfg.idle_threshold
            run_h, run_end = runs.get(iv.owner, (0.0, None))
            if idle:
                cap = capacity_of(iv.v)
                if iv.owner is not None:
                    u.idle_h += h
                    total.idle_h += h
                    if cap and iv.v.get("fb_used", 0.0) / cap >= cfg.hoard_fraction:
                        u.hoard_h += h
                        total.hoard_h += h
                contiguous = run_end is not None and abs(run_end - iv.start) < 1e-6
                run_h = (run_h if contiguous else 0.0) + iv.dt / 3600
                runs[iv.owner] = (run_h, iv.start + iv.dt)
                if run_h > u.longest_idle_h:
                    u.longest_idle_h, u.longest_idle_gpu = run_h, g.key
            else:
                runs[iv.owner] = (0.0, iv.start + iv.dt)
        if not seen_sm:
            no_sm.append(g.key)
        findings.extend(_xid_findings(g))

    for u in owners.values():
        findings.extend(_owner_findings(u, cfg))
    if unalloc.alloc_h > 0:
        findings.append(
            Finding(
                "UNALLOCATED",
                "medium",
                UNALLOCATED,
                f"{unalloc.alloc_h:.1f} GPU-h with no pod attached "
                f"(on {len(unalloc.gpus)} distinct GPUs): capacity nobody requested",
                _price(cfg, unalloc.alloc_h),
            )
        )
    if no_sm:
        findings.append(
            Finding(
                "NO_SM_METRIC",
                "info",
                "fleet",
                f"{len(no_sm)}/{len(fleet)} GPUs export no SM-activity field, so busy is "
                "graphics-engine time only; enable DCGM_FI_PROF_SM_UTIL_RATIO "
                "(commented out in default-counters.csv) to see how much of each SM is used",
            )
        )
    if schemas["mixed"] or (schemas["legacy"] and schemas["new"]):
        findings.append(
            Finding(
                "SCHEMA_MIX",
                "info",
                "fleet",
                f"{schemas['legacy']} GPUs on pre-4.9 names, {schemas['new']} on 4.9+ names, "
                f"{schemas['mixed']} switched in the window; units normalised "
                "(% -> ratio, MiB -> bytes). Dashboards on one schema go blank on the other",
            )
        )
    sev = {"high": 0, "medium": 1, "info": 2}
    findings.sort(key=lambda f: (sev[f.severity], -(f.cost or 0.0), f.subject))
    return Report(
        cfg,
        start if start < math.inf else 0.0,
        end if end > -math.inf else 0.0,
        len(fleet),
        observed,
        no_data_total / 3600,
        owners,
        unalloc,
        total,
        schemas,
        findings,
    )


def _owner_findings(u: Usage, cfg: Config) -> list[Finding]:
    out = []
    if u.longest_idle_h >= cfg.idle_min_hours:
        frac = u.idle_h / u.alloc_h if u.alloc_h else 0.0
        out.append(
            Finding(
                "IDLE_ALLOCATED",
                "high" if frac >= 0.5 else "medium",
                u.owner,
                f"{u.idle_h:.1f} of {u.alloc_h:.1f} allocated GPU-h idle "
                f"(busy < {cfg.idle_threshold:.0%}); longest idle run {u.longest_idle_h:.1f} h "
                f"on {u.longest_idle_gpu}",
                _price(cfg, u.idle_h),
            )
        )
    if u.hoard_h >= cfg.idle_min_hours:
        out.append(
            Finding(
                "MEMORY_HOARD",
                "medium",
                u.owner,
                f"held >= {cfg.hoard_fraction:.0%} of GPU memory while idle for {u.hoard_h:.1f} "
                "GPU-h: memory allocated, compute not (a stalled job, or a server with no "
                "traffic: vLLM preallocates its KV cache, so memory never drops)",
            )
        )
    util = u.mean("gr_active") if u.mean("gr_active") is not None else u.mean("gpu_util")
    sm = u.mean("sm_active")
    if (
        util is not None
        and sm is not None
        and u.coverage("sm_active") >= 0.5
        and util >= cfg.inflated_util
        and sm <= cfg.inflated_sm
    ):
        out.append(
            Finding(
                "UTIL_INFLATED",
                "medium",
                u.owner,
                f"GPU looks {util:.0%} busy but SMs are {sm:.0%} active: a kernel is "
                "always running, on few SMs (small batches, launch-bound). Busy is not efficient",
            )
        )
    return out


def _xid_findings(g: GpuSeries) -> list[Finding]:
    """XID_ERROR is a gauge holding the *last* code: count changes, not samples."""
    out, last = [], 0.0
    for t in sorted(g.rows):
        for owner, v in g.rows[t].items():
            code = v.get("xid")
            if code is None:
                continue
            if code and code != last:
                when = datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%d %H:%M")
                who = f" while allocated to {owner}" if owner else ""
                out.append(Finding("XID", "high", g.key, f"XID {int(code)} at {when} UTC{who}"))
            last = code
    return out


# ----------------------------------------------------------------------------- render


def _pct(x: float | None) -> str:
    return "  n/a" if x is None else f"{x:5.0%}"


def _money(x: float | None) -> str:
    return "" if x is None else f"${x:,.0f}"


def render(rep: Report) -> str:
    cfg = rep.cfg
    fmt = "%Y-%m-%d %H:%M"
    a, un = rep.allocated, rep.unallocated
    obs = rep.observed_h or 1.0
    lines = [
        f"GPU fleet report  {datetime.fromtimestamp(rep.start, UTC).strftime(fmt)} -> "
        f"{datetime.fromtimestamp(rep.end, UTC).strftime(fmt)} UTC ({rep.window_h:.1f} h)",
        f"{rep.gpus} GPUs | {rep.observed_h:.1f} GPU-h in window | "
        f"{rep.no_data_h:.2f} GPU-h no data (gap policy: {cfg.gap_policy})",
        f"allocated {a.alloc_h:.1f} GPU-h ({a.alloc_h / obs:.0%}) | idle while allocated "
        f"{a.idle_h:.1f} GPU-h ({a.idle_h / a.alloc_h if a.alloc_h else 0:.0%} of allocated) | "
        f"unallocated {un.alloc_h:.1f} GPU-h",
        "",
        "Utilisation over allocated GPU-h (time-weighted; [coverage]):",
    ]
    for canon, label in (
        ("gpu_util", "GPU_UTIL (nvidia-smi)"),
        ("gr_active", "graphics engine active"),
        ("sm_active", "SM active"),
        ("tensor_active", "tensor pipe active"),
    ):
        lines.append(f"  {label:<24}{_pct(a.mean(canon))}  [{a.coverage(canon):.0%}]")
    lines += [
        "",
        f"{'owner':<32}{'GPUs':>5}{'alloc_h':>9}{'idle_h':>8}{'idle':>6}"
        f"{'busy':>6}{'SM':>6}{'tensor':>7}{'kWh':>7}{'idle $':>9}",
    ]
    rows = sorted(rep.owners.values(), key=lambda u: (-u.idle_h, u.owner))
    for u in [*rows, un]:
        busy = u.mean("gr_active") if u.mean("gr_active") is not None else u.mean("gpu_util")
        idle_pct = u.idle_h / u.alloc_h if u.alloc_h and u is not un else None
        cost = _price(cfg, u.idle_h if u is not un else u.alloc_h)
        lines.append(
            f"{u.owner:<32}{len(u.gpus):>5}{u.alloc_h:>9.1f}{u.idle_h:>8.1f}{_pct(idle_pct):>6}"
            f"{_pct(busy):>6}{_pct(u.mean('sm_active')):>6}{_pct(u.mean('tensor_active')):>7}"
            f"{u.energy_kwh:>7.1f}{_money(cost):>9}"
        )
    lines += ["", "Findings:"]
    for f in rep.findings:
        cost = f" [{_money(f.cost)}]" if f.cost is not None else ""
        lines.append(f"  [{f.severity}] {f.kind} {f.subject}: {f.message}{cost}")
    return "\n".join(lines)


def to_dict(rep: Report) -> dict:
    def usage(u: Usage) -> dict:
        return {
            "gpus": sorted(u.gpus),
            "alloc_h": round(u.alloc_h, 4),
            "idle_h": round(u.idle_h, 4),
            "hoard_h": round(u.hoard_h, 4),
            "energy_kwh": round(u.energy_kwh, 4),
            "longest_idle_h": round(u.longest_idle_h, 4),
            "means": {c: u.mean(c) for c in UTIL_KEYS},
        }

    return {
        "start": rep.start,
        "end": rep.end,
        "gpus": rep.gpus,
        "observed_h": rep.observed_h,
        "no_data_h": rep.no_data_h,
        "allocated": usage(rep.allocated),
        "unallocated": usage(rep.unallocated),
        "owners": {k: usage(v) for k, v in sorted(rep.owners.items())},
        "schemas": rep.schemas,
        "findings": [f.__dict__ for f in rep.findings],
    }


# ----------------------------------------------------------------------------- synthetic fleet

DEMO_START = datetime(2026, 12, 25, tzinfo=UTC).timestamp()
H100_MIB = 81559  # what nvidia-smi / DCGM report as total memory on an H100 80GB HBM3
H100 = "NVIDIA H100 80GB HBM3"


def _serving_load(h: float) -> float:
    """Diurnal request load: 0 at 03:00, 0.9 at 15:00."""
    return 0.9 * (0.5 - 0.5 * math.cos(2 * math.pi * (h - 3) / 24))


def _workload(host: str, idx: int, h: float) -> tuple[str, str, dict[str, float]] | None:
    """Return (namespace, pod, metrics) for this GPU at hour h, or None if unallocated."""
    idle = {"gpu_util": 0.0, "gr": 0.0, "sm": 0.0, "tensor": 0.0}
    if host == "node-a":
        if idx <= 3:  # one pod holding 4 GPUs (torchrun); stalls for 3 h (NCCL hang)
            busy = {"gpu_util": 1.0, "gr": 0.97, "sm": 0.82, "tensor": 0.48}
            m = idle if 14 <= h < 17 else busy
            return "train", "llm-pretrain-7b-0", {**m, "fb": 0.92}
        if idx in (4, 5):
            return "serving", f"vllm-llama-8b-{idx - 4}", _serving(h)
        if idx == 6:  # notebook used 10:00-12:00, holding tensors all day
            m = {"gpu_util": 0.7, "gr": 0.68, "sm": 0.45, "tensor": 0.25} if 10 <= h < 12 else idle
            return "research", "jupyter-alice", {**m, "fb": 0.35}
        return None
    if idx == 0:
        return "serving", "vllm-llama-8b-2", _serving(h)
    if idx == 1:  # embedding job with tiny batches: always a kernel running, few SMs busy
        return (
            "batch",
            "embedder-0",
            {"gpu_util": 0.96, "gr": 0.95, "sm": 0.07, "tensor": 0.03, "fb": 0.22},
        )
    if idx in (2, 3):
        if 6 <= h < 20:
            m = {"gpu_util": 0.99, "gr": 0.96, "sm": 0.7, "tensor": 0.4, "fb": 0.6}
            return "train", f"finetune-lora-{idx - 2}", m
        return None
    if idx in (6, 7):  # two GPUs requested for a dev box, never used
        return "research", "vscode-bob", {**idle, "fb": 0.02}
    return None


def _serving(h: float) -> dict[str, float]:
    load = _serving_load(h)
    util = min(1.0, 3 * load)
    return {"gpu_util": util, "gr": 0.98 * util, "sm": 0.6 * load, "tensor": 0.35 * load, "fb": 0.9}


def synthetic_fleet(seed: int = 7, hours: float = 24.0, step: float = 60.0) -> list[Sample]:
    """16 H100s on two nodes for one day. Clearly synthetic, built to exercise every finding.

    node-a runs dcgm-exporter < 4.9 (legacy names, %, MiB) until 12:00, then 4.9+.
    node-b runs 4.9+ with a custom CSV that adds SM activity. node-b GPU 0 (a vLLM
    replica) loses 40 minutes of scrapes at 14:00, near peak traffic.
    """
    rng = random.Random(seed)
    out: list[Sample] = []
    n = int(hours * 3600 / step)

    def noisy(x: float) -> float:
        return 0.0 if x == 0 else min(1.0, max(0.0, x + rng.gauss(0, 0.02)))

    for host in ("node-a", "node-b"):
        for idx in range(8):
            uuid = f"GPU-{'a' if host == 'node-a' else 'b'}{idx:07d}-0000-4000-8000-000000000000"
            for k in range(n):
                h = k * step / 3600
                ts = DEMO_START + k * step
                if host == "node-b" and idx == 0 and 14.0 <= h < 14 + 40 / 60:
                    continue
                legacy = host == "node-a" and h < 12
                labels = {
                    "gpu": str(idx),
                    "UUID": uuid,
                    "device": f"nvidia{idx}",
                    "modelName": H100,
                    ("Hostname" if legacy else "hostname"): host,
                    ("DCGM_FI_DRIVER_VERSION" if legacy else "DCGM_FI_SYSTEM_DRIVER_VERSION"): (
                        "580.95.05"
                    ),
                }
                wl = _workload(host, idx, h)
                if wl is None:
                    m = {"gpu_util": 0.0, "gr": 0.0, "sm": 0.0, "tensor": 0.0, "fb": 0.006}
                else:
                    ns, pod, m = wl
                    labels |= {"namespace": ns, "pod": pod, "container": pod.rsplit("-", 1)[0]}
                gr = noisy(m["gr"])
                vals = {
                    "gpu_util": noisy(m["gpu_util"]),
                    "gr_active": gr,
                    "tensor_active": noisy(m["tensor"]),
                    "power": round(70 + 620 * gr, 1),
                    "xid": 13.0 if (host == "node-a" and idx == 0 and h >= 14) else 0.0,
                }
                if host == "node-b":
                    vals["sm_active"] = noisy(m["sm"])
                used = round(m["fb"] * H100_MIB)
                reserved = 539
                free = H100_MIB - used - reserved
                for canon, v in vals.items():
                    f = FIELD_BY_CANON[canon]
                    if legacy:
                        if canon == "gpu_util":
                            out.append(Sample(f.old, labels, float(round(v * 100)), ts))
                        else:
                            out.append(Sample(f.old, labels, v, ts))
                    else:
                        out.append(Sample(f.new, labels, v, ts))
                for canon, mib in (("fb_used", used), ("fb_free", free), ("fb_reserved", reserved)):
                    f = FIELD_BY_CANON[canon]
                    if legacy:
                        out.append(Sample(f.old, labels, float(mib), ts))
                    else:
                        out.append(Sample(f.new, labels, float(mib * MIB), ts))
                if not legacy:
                    out.append(Sample(FIELDS[7].new, labels, float(H100_MIB * MIB), ts))
    return out


# ----------------------------------------------------------------------------- experiments


def experiments(samples: list[Sample], price: float) -> str:
    fleet = normalise(samples)
    lines = [
        "Gap policy (node-b GPU 0, a vLLM replica, loses 40 min of scrapes at 14:00, near peak):"
    ]
    lines.append(
        f"  {'policy':<9}{'no-data GPU-h':>15}{'vllm-2 alloc h':>16}{'idle h':>8}{'busy h':>8}"
    )
    for pol in GAP_POLICIES:
        r = build_report(fleet, Config(gap_policy=pol, gpu_hour_price=price))
        v2 = r.owners["serving/vllm-llama-8b-2"]
        lines.append(
            f"  {pol:<9}{r.no_data_h:>15.2f}{v2.alloc_h:>16.2f}{v2.idle_h:>8.2f}"
            f"{v2.sums['gr_active']:>8.2f}"
        )
    lines += ["", "Idle threshold sweep (busy = graphics engine active):"]
    lines.append(f"  {'threshold':<11}{'idle GPU-h':>11}{'idle %':>8}{'idle $':>9}")
    for thr in (0.01, 0.02, 0.05, 0.10, 0.20):
        r = build_report(fleet, Config(idle_threshold=thr, gpu_hour_price=price))
        a = r.allocated
        lines.append(
            f"  {thr:<11.2f}{a.idle_h:>11.1f}{a.idle_h / a.alloc_h:>8.0%}"
            f"{_money(a.idle_h * price):>9}"
        )
    raw = build_report(normalise(samples, convert_units=False), Config())
    good = build_report(fleet, Config())
    lines += [
        "",
        "Schema mix: reading legacy values as 4.9+ units vs normalising:",
        f"  {'':<22}{'GPU_UTIL mean':>14}{'hoard GPU-h':>13}",
        f"  {'legacy read as new':<22}{raw.allocated.mean('gpu_util'):>14.2f}"
        f"{raw.allocated.hoard_h:>13.1f}",
        f"  {'normalised':<22}{good.allocated.mean('gpu_util'):>14.2f}"
        f"{good.allocated.hoard_h:>13.1f}",
        "  (hoarding is a used/capacity ratio, so it survives the unit change; "
        "anything absolute does not)",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- rules

GROUP_BY = "UUID, GPU_I_ID, namespace, pod, container"
RECORDED = (
    ("gpu_util", "gpu:gpu_util:ratio"),
    ("gr_active", "gpu:gr_active:ratio"),
    ("sm_active", "gpu:sm_active:ratio"),
    ("tensor_active", "gpu:tensor_active:ratio"),
    ("fb_used", "gpu:fb_used:bytes"),
    ("power", "gpu:power:watts"),
)


def unify_expr(f: Field) -> str:
    """One series per GPU/pod across both schemas.

    ``max by`` drops the labels that 4.9 renamed (Hostname -> hostname, driver
    version), so old and new series of one GPU collapse to the same label set and
    ``or`` prefers the 4.9+ value. A plain ``new or old`` keeps both, because the
    label sets differ.
    """
    new = f"max by ({GROUP_BY}) ({f.new})"
    old = f"max by ({GROUP_BY}) ({f.old})"
    if f.old_op is not None:
        old = f"{old} {f.old_op[0]} {f.old_op[1]}"
    return f"{new} or {old}"


def rule_groups(idle_threshold: float = 0.05) -> dict:
    cap_legacy = (
        f"max by ({GROUP_BY}) (DCGM_FI_DEV_FB_USED + DCGM_FI_DEV_FB_FREE "
        f"+ DCGM_FI_DEV_FB_RESERVED) * {MIB}"
    )
    rules: list[dict] = [
        {"record": name, "expr": unify_expr(FIELD_BY_CANON[c])} for c, name in RECORDED
    ]
    rules += [
        {
            "record": "gpu:fb_capacity:bytes",
            "expr": f"max by ({GROUP_BY}) (DCGM_FI_DEV_FB_CAPACITY_BYTES) or {cap_legacy}",
        },
        {"record": "gpu:busy:ratio", "expr": "gpu:gr_active:ratio or gpu:gpu_util:ratio"},
        {
            "record": "namespace:gpu_allocated:count",
            "expr": 'count by (namespace) (gpu:busy:ratio{pod!=""})',
        },
        {
            "record": "namespace:gpu_idle:count",
            "expr": f'count by (namespace) (gpu:busy:ratio{{pod!=""}} < {idle_threshold})',
        },
    ]
    alerts = [
        {
            "alert": "GPUAllocatedButIdle",
            "expr": f'max_over_time(gpu:busy:ratio{{pod!=""}}[30m]) < {idle_threshold}',
            "for": "90m",
            "labels": {"severity": "ticket"},
            "annotations": {
                "summary": "GPU {{ $labels.UUID }} held by {{ $labels.namespace }}/"
                "{{ $labels.pod }} has been idle for 90m+",
                "description": "Graphics engine active below "
                f"{idle_threshold:.0%} for every sample of the last 30m, for 90m. "
                "Release the GPU or scale the workload to zero.",
            },
        },
        {
            "alert": "DCGMMetricsMissing",
            "expr": "absent(DCGM_FI_DEV_GPU_UTIL_RATIO) and absent(DCGM_FI_DEV_GPU_UTIL)",
            "for": "10m",
            "labels": {"severity": "ticket"},
            "annotations": {
                "summary": "No GPU utilisation series under either DCGM schema",
                "description": "dcgm-exporter is down or its metric list changed. "
                "Utilisation and idle reports are blind.",
            },
        },
    ]
    return {
        "groups": [
            {"name": "dcgm-normalise", "rules": rules},
            {"name": "dcgm-waste-alerts", "rules": alerts},
        ]
    }


def _scalar(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int | float):
        return repr(v)
    return json.dumps(v)  # a JSON string is a valid YAML double-quoted scalar


def to_yaml(obj, ind: int = 0) -> str:
    """Minimal YAML emitter for dict/list/str/number trees (keeps the module stdlib-only)."""
    return "\n".join(_yaml_lines(obj, ind)) + "\n"


def _yaml_lines(obj, ind: int) -> list[str]:
    pad = "  " * ind
    lines: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, dict | list) and v:
                lines.append(f"{pad}{k}:")
                lines.extend(_yaml_lines(v, ind + 1))
            elif isinstance(v, dict | list):
                lines.append(f"{pad}{k}: {'{}' if isinstance(v, dict) else '[]'}")
            else:
                lines.append(f"{pad}{k}: {_scalar(v)}")
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict | list) and item:
                sub = _yaml_lines(item, ind + 1)
                lines.append(f"{pad}- {sub[0].lstrip()}")
                lines.extend(sub[1:])
            else:
                lines.append(f"{pad}- {_scalar(item)}")
    else:
        lines.append(f"{pad}{_scalar(obj)}")
    return lines


# ----------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo", action="store_true", help="synthetic 16-GPU day")
    src.add_argument("--query-range", metavar="JSON", help="saved /api/v1/query_range response")
    src.add_argument("--exposition", nargs="+", metavar="FILE", help="/metrics snapshots")
    src.add_argument("--prometheus", metavar="URL", help="query a live Prometheus")
    src.add_argument("--emit-rules", action="store_true", help="print Prometheus rules")
    p.add_argument("--hours", type=float, default=24.0, help="window for --prometheus")
    p.add_argument("--step", type=float, default=60.0, help="seconds, for --prometheus")
    p.add_argument("--price", type=float, help="$/GPU-hour for cost columns (an input)")
    p.add_argument("--idle-threshold", type=float, default=0.05)
    p.add_argument("--max-gap", type=float, default=300.0, help="seconds")
    p.add_argument("--gap-policy", choices=GAP_POLICIES, default="unknown")
    p.add_argument("--experiments", action="store_true", help="with --demo: print sweeps")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    if a.emit_rules:
        sys.stdout.write(to_yaml(rule_groups(a.idle_threshold)))
        return 0
    if a.demo:
        samples = synthetic_fleet()
    elif a.query_range:
        with open(a.query_range) as fh:
            samples = parse_query_range(json.load(fh))
    elif a.exposition:
        samples = []
        for path in a.exposition:
            with open(path) as fh:
                samples += parse_exposition(fh.read(), default_ts=os.path.getmtime(path))
    else:
        end = datetime.now(UTC).timestamp()
        samples = fetch_prometheus(a.prometheus, end - a.hours * 3600, end, a.step)
    cfg = Config(
        idle_threshold=a.idle_threshold,
        max_gap=a.max_gap,
        gap_policy=a.gap_policy,
        gpu_hour_price=a.price,
    )
    rep = build_report(normalise(samples), cfg)
    print(json.dumps(to_dict(rep), indent=2) if a.json else render(rep))
    if a.experiments and a.demo:
        print()
        print(experiments(samples, a.price if a.price is not None else 0.0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
