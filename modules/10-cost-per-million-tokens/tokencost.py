#!/usr/bin/env python3
"""What does 1M tokens really cost when you self-host, and when does it beat an API?

The cost per token of a self-hosted model is not a constant. It depends on:

1. the operating point: how many sequences one replica decodes at once while
   still meeting the per-token latency SLO (TPOT). This comes from a roofline
   step model with chunked prefill mixed into decode steps;
2. the traffic mix: prefill tokens are cheap while the step is memory-bound,
   and expensive once they push the step into the compute-bound regime;
3. utilization: the share of paid GPU-hours that serve traffic. This is not a
   knob. It follows from the traffic shape and the scaling policy.

Prices are inputs, not facts. The defaults in the CLI are illustrative round
numbers. Pass your own contract or list prices.

Standard library only.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass

# --------------------------------------------------------------------------- hardware / models


@dataclass(frozen=True)
class GPU:
    name: str
    mem_gb: float  # datasheet capacity, treated as 1e9 bytes (conservative)
    bf16_tflops: float  # dense (no sparsity) BF16 tensor-core peak
    hbm_tbps: float  # peak memory bandwidth, TB/s


# Datasheet figures. Dense BF16 = half of NVIDIA's "with sparsity" number.
GPUS: dict[str, GPU] = {
    g.name: g
    for g in (
        GPU("h100-sxm", 80, 989.0, 3.35),
        GPU("h200", 141, 989.0, 4.8),
        GPU("a100-80", 80, 312.0, 2.039),
        GPU("l40s", 48, 362.0, 0.864),
        GPU("l4", 24, 121.0, 0.300),
    )
}


@dataclass(frozen=True)
class Model:
    name: str
    n_params: float
    n_layers: int
    hidden: int  # query heads * head_dim, used for attention FLOPs
    kv_heads: int
    head_dim: int
    bytes_per_param: float = 2.0  # BF16 weights
    kv_bytes_per_elem: float = 2.0  # BF16 KV cache

    @property
    def weight_bytes(self) -> float:
        return self.n_params * self.bytes_per_param

    @property
    def kv_bytes_per_token(self) -> float:
        return 2 * self.n_layers * self.kv_heads * self.head_dim * self.kv_bytes_per_elem


MODELS: dict[str, Model] = {
    m.name: m
    for m in (
        Model("llama-3.1-8b", 8.03e9, 32, 4096, 8, 128),
        Model("llama-3.1-70b", 70.6e9, 80, 8192, 8, 128),
    )
}


@dataclass(frozen=True)
class Efficiency:
    """Achievable fractions of peak. These are assumptions; calibrate them
    against a load test (module 03) on your own stack."""

    mfu: float = 0.5  # model FLOPs utilization in compute-bound steps
    mbu: float = 0.8  # memory-bandwidth utilization in memory-bound steps
    overhead_s: float = 0.001  # scheduler + sampling + kernel launch, per step
    tp_efficiency: float = 0.85  # step-time penalty for tensor-parallel all-reduce (tp > 1)
    gpu_mem_util: float = 0.9  # vLLM --gpu-memory-utilization
    reserve_gb_per_gpu: float = 2.0  # activations, CUDA graphs, fragmentation


# --------------------------------------------------------------------------- operating point


@dataclass(frozen=True)
class Workload:
    prompt_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        if self.prompt_tokens < 0 or self.output_tokens < 1:
            raise ValueError("need prompt_tokens >= 0 and output_tokens >= 1")

    @property
    def prefill_per_output(self) -> float:
        """r: prompt tokens to prefill for every output token, in steady state."""
        return self.prompt_tokens / self.output_tokens

    @property
    def mean_context(self) -> float:
        """Average cached tokens per decoding sequence: p + o/2."""
        return self.prompt_tokens + self.output_tokens / 2


@dataclass(frozen=True)
class Replica:
    model: Model
    gpu: GPU
    tp: int = 1
    eff: Efficiency = Efficiency()

    def kv_capacity_bytes(self) -> float:
        usable = self.tp * (self.gpu.mem_gb * self.eff.gpu_mem_util - self.eff.reserve_gb_per_gpu)
        return usable * 1e9 - self.model.weight_bytes

    def fits(self) -> bool:
        return self.kv_capacity_bytes() > 0

    def roofline(self, batch: float, w: Workload) -> tuple[float, float]:
        """(compute s, memory s) for one steady-state step, per GPU, no overhead.

        Each step decodes `batch` sequences (one output token each) and, with
        chunked prefill, prefills batch * r prompt tokens so that admissions
        keep pace with completions.
        """
        m, r = self.model, w.prefill_per_output
        attn = 4 * m.n_layers * m.hidden  # FLOPs per (query token, cached token) pair
        decode_flops = batch * (2 * m.n_params + attn * w.mean_context)
        prefill_flops = batch * r * (2 * m.n_params + attn * w.prompt_tokens / 2)
        flops = (decode_flops + prefill_flops) / self.tp
        bytes_ = (m.weight_bytes + batch * w.mean_context * m.kv_bytes_per_token) / self.tp
        t_compute = flops / (self.gpu.bf16_tflops * 1e12 * self.eff.mfu)
        t_memory = bytes_ / (self.gpu.hbm_tbps * 1e12 * self.eff.mbu)
        return t_compute, t_memory

    def step_time(self, batch: float, w: Workload) -> float:
        t = max(self.roofline(batch, w))
        if self.tp > 1:
            t /= self.eff.tp_efficiency
        return self.eff.overhead_s + t

    def kv_batch_limit(self, w: Workload) -> int:
        return max(
            0, int(self.kv_capacity_bytes() // (w.mean_context * self.model.kv_bytes_per_token))
        )


@dataclass(frozen=True)
class OperatingPoint:
    batch: int
    step_s: float  # = TPOT/ITL for every decoding sequence
    output_tps: float
    input_tps: float
    limit: str  # what stopped the batch growing: "slo", "kv" or "batch-cap"
    regime: str  # "compute" or "memory" bound at this batch

    @property
    def total_tps(self) -> float:
        return self.output_tps + self.input_tps


def operating_point(
    rep: Replica, w: Workload, tpot_slo_s: float, max_batch: int = 1024
) -> OperatingPoint | None:
    """Largest decode batch that meets the TPOT SLO and fits the KV cache.
    None if the model does not fit or even batch=1 misses the SLO."""
    if not rep.fits():
        return None
    kv_cap = rep.kv_batch_limit(w)
    hi_cap = min(kv_cap, max_batch)
    if hi_cap < 1 or rep.step_time(1, w) > tpot_slo_s:
        return None
    lo, hi = 1, hi_cap  # step_time is increasing in batch: binary search
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if rep.step_time(mid, w) <= tpot_slo_s:
            lo = mid
        else:
            hi = mid - 1
    b = lo
    limit = "slo"
    if b == hi_cap:
        limit = "kv" if kv_cap <= max_batch else "batch-cap"
    t = rep.step_time(b, w)
    tc, tm = rep.roofline(b, w)
    return OperatingPoint(
        batch=b,
        step_s=t,
        output_tps=b / t,
        input_tps=b * w.prefill_per_output / t,
        limit=limit,
        regime="compute" if tc >= tm else "memory",
    )


# --------------------------------------------------------------------------- cost


@dataclass(frozen=True)
class Prices:
    gpu_hourly: float  # $ per GPU-hour
    overhead_frac: float = 0.0  # CPU, network, storage, on-call as a fraction of GPU spend


def replica_hourly(rep: Replica, prices: Prices) -> float:
    return rep.tp * prices.gpu_hourly * (1 + prices.overhead_frac)


@dataclass(frozen=True)
class TokenCost:
    per_m_blended: float  # $ per 1M tokens of this mix (input + output)
    per_m_output: float  # $ per 1M output tokens if all spend is charged to output
    per_1k_requests: float


def token_cost(
    rep: Replica, op: OperatingPoint, w: Workload, prices: Prices, utilization: float = 1.0
) -> TokenCost:
    if not 0 < utilization <= 1:
        raise ValueError("utilization must be in (0, 1]")
    per_s = replica_hourly(rep, prices) / 3600 / utilization
    req_per_s = op.output_tps / w.output_tokens
    return TokenCost(
        per_m_blended=per_s / op.total_tps * 1e6,
        per_m_output=per_s / op.output_tps * 1e6,
        per_1k_requests=per_s / req_per_s * 1e3,
    )


def api_cost_per_m_blended(w: Workload, price_in: float, price_out: float) -> float:
    """$ per 1M tokens of this mix at per-1M input/output list prices."""
    return (w.prompt_tokens * price_in + w.output_tokens * price_out) / (
        w.prompt_tokens + w.output_tokens
    )


def breakeven_utilization(full_util_cost_per_m: float, api_per_m: float) -> float:
    """u* such that self-host cost / u* == API cost. > 1 means never cheaper."""
    return full_util_cost_per_m / api_per_m


# --------------------------------------------------------------------------- fleet / utilization


def diurnal_profile(peak_rps: float, trough_ratio: float, peak_hour: int = 14) -> list[float]:
    """24 hourly mean request rates on a cosine between trough and peak."""
    if not 0 <= trough_ratio <= 1:
        raise ValueError("trough_ratio must be in [0, 1]")
    trough = peak_rps * trough_ratio
    mean, amp = (peak_rps + trough) / 2, (peak_rps - trough) / 2
    return [mean + amp * math.cos(2 * math.pi * (h - peak_hour) / 24) for h in range(24)]


@dataclass(frozen=True)
class FleetResult:
    policy: str
    replicas: list[int]
    replica_hours: int
    utilization: float  # served work / provisioned capacity

    @property
    def peak_replicas(self) -> int:
        return max(self.replicas)


def plan_fleet(
    rates_rps: Sequence[float],
    capacity_rps: float,
    policy: str = "autoscale",
    headroom: float = 0.2,
    min_replicas: int = 1,
) -> FleetResult:
    """Replicas per hour. `static` provisions every hour for the peak; `autoscale`
    follows each hour's rate. Both keep `headroom` spare capacity for bursts."""
    if capacity_rps <= 0:
        raise ValueError("capacity_rps must be > 0")

    def need(rate: float) -> int:
        return max(min_replicas, math.ceil(rate * (1 + headroom) / capacity_rps - 1e-9))

    if policy == "static":
        replicas = [need(max(rates_rps))] * len(rates_rps)
    elif policy == "autoscale":
        replicas = [need(r) for r in rates_rps]
    else:
        raise ValueError(f"unknown policy {policy!r}")
    hours = sum(replicas)
    util = sum(rates_rps) / (hours * capacity_rps)
    return FleetResult(policy, replicas, hours, util)


# --------------------------------------------------------------------------- CLI


def _replica(a: argparse.Namespace, gpu: str | None = None, tp: int | None = None) -> Replica:
    return Replica(MODELS[a.model], GPUS[gpu or a.gpu], tp or a.tp)


def _min_tp(model: Model, gpu: GPU, w: Workload, slo: float) -> tuple[int, OperatingPoint] | None:
    for tp in (1, 2, 4, 8):
        op = operating_point(Replica(model, gpu, tp), w, slo)
        if op:
            return tp, op
    return None


def cmd_point(a: argparse.Namespace) -> None:
    rep, w = _replica(a), Workload(a.prompt, a.output)
    op = operating_point(rep, w, a.tpot_ms / 1e3)
    if op is None:
        print("infeasible: model does not fit, or batch=1 already misses the TPOT SLO")
        return
    prices = Prices(a.gpu_hourly, a.overhead)
    c = token_cost(rep, op, w, prices, a.util)
    api = api_cost_per_m_blended(w, a.api_in, a.api_out)
    full = token_cost(rep, op, w, prices, 1.0)
    print(f"{rep.model.name} on {a.tp}x {rep.gpu.name}, p={w.prompt_tokens} o={w.output_tokens}")
    print(
        f"  batch {op.batch} ({op.limit}-limited, {op.regime}-bound), step {op.step_s * 1e3:.1f} ms"
    )
    print(f"  throughput: {op.output_tps:,.0f} out tok/s + {op.input_tps:,.0f} in tok/s")
    print(f"  replica cost ${replica_hourly(rep, prices):.2f}/h at utilization {a.util:.0%}")
    print(f"  self-host: ${c.per_m_blended:.3f}/M blended, ${c.per_m_output:.3f}/M output,")
    print(f"             ${c.per_1k_requests:.3f} per 1k requests")
    print(f"  API:       ${api:.3f}/M blended (in ${a.api_in}/M, out ${a.api_out}/M)")
    print(f"  break-even utilization: {breakeven_utilization(full.per_m_blended, api):.1%}")


def cmd_gpus(a: argparse.Namespace) -> None:
    w, slo = Workload(a.prompt, a.output), a.tpot_ms / 1e3
    model = MODELS[a.model]
    prices = dict(zip(GPUS, a.prices, strict=True))
    api = api_cost_per_m_blended(w, a.api_in, a.api_out)
    print(f"{model.name}, p={w.prompt_tokens} o={w.output_tokens}, TPOT <= {a.tpot_ms:g} ms")
    print(f"{'gpu':<9} {'tp':>2} {'$/GPU-h':>7} {'batch':>5} {'limit':>9} {'out tok/s':>9} "
          f"{'$/M blend':>9} {'break-even u':>12}")  # fmt: skip
    for name, gpu in GPUS.items():
        found = _min_tp(model, gpu, w, slo)
        if not found:
            print(f"{name:<9}  -  infeasible")
            continue
        tp, op = found
        rep = Replica(model, gpu, tp)
        c = token_cost(rep, op, w, Prices(prices[name], a.overhead))
        u = breakeven_utilization(c.per_m_blended, api)
        print(f"{name:<9} {tp:>2} {prices[name]:>7.2f} {op.batch:>5} {op.limit:>9} "
              f"{op.output_tps:>9,.0f} {c.per_m_blended:>9.3f} {u:>12.1%}")  # fmt: skip


def cmd_slo(a: argparse.Namespace) -> None:
    rep, w = _replica(a), Workload(a.prompt, a.output)
    prices = Prices(a.gpu_hourly, a.overhead)
    print(f"{rep.model.name} on {a.tp}x {rep.gpu.name}, p={w.prompt_tokens} o={w.output_tokens}")
    print(
        f"{'TPOT SLO':>8} {'batch':>5} {'limit':>9} {'bound':>7} {'out tok/s':>9} {'$/M blend':>9}"
    )
    for ms in a.tpot_list:
        op = operating_point(rep, w, ms / 1e3)
        if op is None:
            print(f"{ms:>6g}ms  infeasible")
            continue
        c = token_cost(rep, op, w, prices)
        print(f"{ms:>6g}ms {op.batch:>5} {op.limit:>9} {op.regime:>7} "
              f"{op.output_tps:>9,.0f} {c.per_m_blended:>9.3f}")  # fmt: skip


MIXES = {"chat": (500, 250), "rag": (4000, 300), "summarize": (8000, 400), "generate": (200, 1500)}


def cmd_mix(a: argparse.Namespace) -> None:
    rep = _replica(a)
    prices = Prices(a.gpu_hourly, a.overhead)
    print(f"{rep.model.name} on {a.tp}x {rep.gpu.name}, TPOT <= {a.tpot_ms:g} ms")
    print(f"{'mix':<10} {'p':>5} {'o':>5} {'batch':>5} {'bound':>7} {'$/M blend':>9} "
          f"{'$/M out':>8} {'API $/M':>8} {'break-even u':>12}")  # fmt: skip
    for name, (p, o) in MIXES.items():
        w = Workload(p, o)
        op = operating_point(rep, w, a.tpot_ms / 1e3)
        if op is None:
            print(f"{name:<10} {p:>5} {o:>5}  infeasible")
            continue
        c = token_cost(rep, op, w, prices)
        api = api_cost_per_m_blended(w, a.api_in, a.api_out)
        u = breakeven_utilization(c.per_m_blended, api)
        print(f"{name:<10} {p:>5} {o:>5} {op.batch:>5} {op.regime:>7} {c.per_m_blended:>9.3f} "
              f"{c.per_m_output:>8.3f} {api:>8.3f} {u:>12.1%}")  # fmt: skip


def cmd_fleet(a: argparse.Namespace) -> None:
    rep, w = _replica(a), Workload(a.prompt, a.output)
    op = operating_point(rep, w, a.tpot_ms / 1e3)
    if op is None:
        print("infeasible")
        return
    prices = Prices(a.gpu_hourly, a.overhead)
    cap = op.output_tps / w.output_tokens
    rates = diurnal_profile(a.peak_rps, a.trough_ratio)
    tokens_per_day = sum(rates) * 3600 * (w.prompt_tokens + w.output_tokens)
    api_day = tokens_per_day / 1e6 * api_cost_per_m_blended(w, a.api_in, a.api_out)
    print(f"{rep.model.name} on {a.tp}x {rep.gpu.name}: {cap:.2f} req/s per replica at SLO")
    print(f"traffic: peak {a.peak_rps:g} req/s, trough {a.trough_ratio:.0%} of peak, "
          f"{tokens_per_day / 1e6:,.0f}M tokens/day")  # fmt: skip
    print(f"{'policy':<10} {'min':>3} {'peak rep':>8} {'rep-h/day':>9} {'util':>6} "
          f"{'$/M blend':>9} {'$/day':>8}")  # fmt: skip
    for policy, min_rep in (("static", 1), ("autoscale", a.min_replicas), ("autoscale", 1)):
        f = plan_fleet(rates, cap, policy, a.headroom, min_rep)
        day = f.replica_hours * replica_hourly(rep, prices)
        print(f"{policy:<10} {min_rep:>3} {f.peak_replicas:>8} {f.replica_hours:>9} "
              f"{f.utilization:>6.1%} {day / tokens_per_day * 1e6:>9.3f} {day:>8,.0f}")  # fmt: skip
    print(f"{'API':<10} {'':>3} {'':>8} {'':>9} {'':>6} "
          f"{api_day / tokens_per_day * 1e6:>9.3f} {api_day:>8,.0f}")  # fmt: skip


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", choices=sorted(MODELS), default="llama-3.1-8b")
    common.add_argument("--gpu", choices=sorted(GPUS), default="h100-sxm")
    common.add_argument("--tp", type=int, default=1)
    common.add_argument("--prompt", type=int, default=500)
    common.add_argument("--output", type=int, default=250)
    common.add_argument("--tpot-ms", type=float, default=50.0)
    common.add_argument("--gpu-hourly", type=float, default=2.50, help="$ per GPU-hour (input)")
    common.add_argument("--overhead", type=float, default=0.15, help="non-GPU cost fraction")
    common.add_argument("--api-in", type=float, default=0.20, help="API $ per 1M input tokens")
    common.add_argument("--api-out", type=float, default=0.60, help="API $ per 1M output tokens")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("point", parents=[common], help="one operating point and its cost")
    s.add_argument("--util", type=float, default=1.0)
    s.set_defaults(fn=cmd_point)

    s = sub.add_parser("gpus", parents=[common], help="compare GPUs (min TP that meets SLO)")
    s.add_argument(
        "--prices", type=float, nargs=len(GPUS), default=[2.50, 3.50, 1.50, 1.00, 0.60],
        help="$ per GPU-hour, in order: " + " ".join(GPUS),
    )  # fmt: skip
    s.set_defaults(fn=cmd_gpus)

    s = sub.add_parser("slo", parents=[common], help="cost vs TPOT SLO")
    s.add_argument("--tpot-list", type=float, nargs="+", default=[15, 20, 30, 50, 80, 120])
    s.set_defaults(fn=cmd_slo)

    s = sub.add_parser("mix", parents=[common], help="cost vs prompt/output mix")
    s.set_defaults(fn=cmd_mix)

    s = sub.add_parser("fleet", parents=[common], help="diurnal traffic -> real utilization")
    s.add_argument("--peak-rps", type=float, default=40.0)
    s.add_argument("--trough-ratio", type=float, default=0.15)
    s.add_argument("--headroom", type=float, default=0.2)
    s.add_argument("--min-replicas", type=int, default=2)
    s.set_defaults(fn=cmd_fleet)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
