"""Step-level simulation of multi-LoRA continuous batching.

Scheduler semantics follow vLLM v1 (vllm/v1/core/sched/scheduler.py @ c314ea5):

* The set of adapters in a batch is the set of adapters with a *running* request.
  It can hold at most ``max_loras`` adapters.
* A waiting request whose adapter is not in that set while the set is full is
  **skipped**. Later requests are still considered, so FCFS order is kept for
  everything that fits. vLLM has no aging: as long as hot adapters keep a
  request running, their slots never drain, and a cold adapter can wait until
  arrivals stop.
* Adapter loads run inside the worker step (set_active_adapters ->
  _apply_adapters -> _load_adapter), so a cold load stalls **the whole batch**.
  Loading from disk to the CPU cache happens on a ``max_cpu_loras`` LRU miss.
  Copying from the CPU into a GPU slot happens when the adapter is not resident
  in one of the ``max_loras`` slots.

The ``aging`` policy is the fix this module proposes. When the oldest blocked
request has waited longer than ``age_s``, the running adapter with the fewest
running requests is chosen as a victim and stops admitting new work. Once its
last request finishes the slot frees up, and the aged request, being first in
FCFS order, takes it.

Every request does one prefill step and then decodes its output tokens one per
step. Step time is ``base + per_seq * running + per_adapter * active_adapters
+ load stalls``. These are model parameters: calibrate them from a real
load test (module 03) before trusting absolute seconds. Relative comparisons
between policies are the point.
"""

from __future__ import annotations

import argparse
import math
import random
from collections import OrderedDict, deque
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SimConfig:
    n_adapters: int = 64
    zipf_s: float = 1.1
    rate: float = 7.0  # requests / s
    duration_s: float = 600.0  # arrival window; the sim then drains
    mean_out_tokens: float = 200.0
    max_seqs: int = 64
    max_loras: int = 4
    max_cpu_loras: int = 64  # all adapters fit in host RAM; vLLM default is max_loras
    step_base_s: float = 0.020
    step_per_seq_s: float = 0.0002
    step_per_adapter_s: float = 0.0
    disk_load_s: float = 0.25  # disk -> CPU cache, per miss
    slot_load_s: float = 0.005  # CPU -> GPU slot, per activation
    policy: str = "vllm"  # "vllm" (skip) | "aging"
    age_s: float = 2.0
    seed: int = 0


@dataclass
class Request:
    rid: int
    adapter: int  # 0 = most popular
    arrival: float
    out_tokens: int
    remaining: int = 0
    first_token: float | None = None
    finished: float | None = None
    admitted: float | None = None


@dataclass
class SimResult:
    cfg: SimConfig
    requests: list[Request]
    sim_time_s: float
    steps: int
    slot_loads: int
    disk_loads: int
    stall_s: float
    max_active_adapters: int
    active_time: dict[int, float]  # distinct running adapters -> seconds spent there
    max_running: int
    tokens: int = field(init=False)

    def __post_init__(self) -> None:
        self.tokens = sum(r.out_tokens for r in self.requests if r.finished is not None)

    def ttfts(self, adapters: range | None = None) -> list[float]:
        return [
            r.first_token - r.arrival
            for r in self.requests
            if r.first_token is not None and (adapters is None or r.adapter in adapters)
        ]


def zipf_weights(n: int, s: float) -> list[float]:
    w = [1.0 / (k**s) for k in range(1, n + 1)]
    z = sum(w)
    return [x / z for x in w]


def make_workload(cfg: SimConfig) -> list[Request]:
    """Poisson arrivals, Zipf adapter popularity, geometric-ish output lengths."""
    rng = random.Random(cfg.seed)
    w = zipf_weights(cfg.n_adapters, cfg.zipf_s)
    cum, acc = [], 0.0
    for x in w:
        acc += x
        cum.append(acc)
    reqs, t = [], 0.0
    while True:
        t += rng.expovariate(cfg.rate)
        if t >= cfg.duration_s:
            return reqs
        adapter = rng.choices(range(cfg.n_adapters), cum_weights=cum)[0]
        out = 1 + int(rng.expovariate(1.0 / (cfg.mean_out_tokens - 1)))
        reqs.append(Request(len(reqs), adapter, t, out, out))


class LRU:
    def __init__(self, cap: int) -> None:
        self.cap, self.d = cap, OrderedDict()

    def touch(self, key: int) -> tuple[bool, int | None]:
        """Returns (hit, evicted_key)."""
        if key in self.d:
            self.d.move_to_end(key)
            return True, None
        self.d[key] = True
        evicted = self.d.popitem(last=False)[0] if len(self.d) > self.cap else None
        return False, evicted


def simulate(cfg: SimConfig, requests: list[Request] | None = None) -> SimResult:
    if cfg.max_loras < 1 or cfg.max_cpu_loras < cfg.max_loras:
        raise ValueError("need 1 <= max_loras <= max_cpu_loras (vLLM rule)")
    if cfg.policy not in ("vllm", "aging"):
        raise ValueError("policy must be 'vllm' or 'aging'")
    reqs = requests if requests is not None else make_workload(cfg)
    for r in reqs:
        r.remaining, r.first_token, r.finished, r.admitted = r.out_tokens, None, None, None
    pending = deque(sorted(reqs, key=lambda r: r.arrival))
    waiting: list[Request] = []
    running: list[Request] = []
    run_count: dict[int, int] = {}  # adapter -> running requests
    gpu, cpu = LRU(cfg.max_loras), LRU(cfg.max_cpu_loras)
    draining: int | None = None  # aging victim adapter
    t, steps, slot_loads, disk_loads, stall, max_active = 0.0, 0, 0, 0, 0.0, 0
    active_time: dict[int, float] = {}
    max_running = 0

    while pending or waiting or running:
        if not waiting and not running:
            t = max(t, pending[0].arrival)
        while pending and pending[0].arrival <= t:
            waiting.append(pending.popleft())

        if draining is not None and draining not in run_count:
            draining = None
        for a in run_count:  # active adapters are used every step: never LRU victims
            gpu.touch(a)
            cpu.touch(a)
        load_s, admitted, kept = 0.0, [], []
        for i, r in enumerate(waiting):
            if len(running) + len(admitted) >= cfg.max_seqs:
                kept.extend(waiting[i:])
                break
            in_set = r.adapter in run_count
            if (not in_set and len(run_count) >= cfg.max_loras) or r.adapter == draining:
                if (
                    cfg.policy == "aging"
                    and draining is None
                    and not in_set
                    and t - r.arrival > cfg.age_s
                ):
                    draining = min(run_count, key=lambda a: (run_count[a], a))
                kept.append(r)
                continue
            if not in_set:
                gpu_hit, _ = gpu.touch(r.adapter)
                if not gpu_hit:
                    slot_loads += 1
                    load_s += cfg.slot_load_s
                    cpu_hit, _ = cpu.touch(r.adapter)
                    if not cpu_hit:
                        disk_loads += 1
                        load_s += cfg.disk_load_s
                else:
                    cpu.touch(r.adapter)
            run_count[r.adapter] = run_count.get(r.adapter, 0) + 1
            r.admitted = t
            admitted.append(r)
        waiting = kept
        running.extend(admitted)
        if not running:
            continue  # everything blocked by the time gate; next arrival advances t

        max_active = max(max_active, len(run_count))
        max_running = max(max_running, len(running))
        dt = (
            cfg.step_base_s
            + cfg.step_per_seq_s * len(running)
            + cfg.step_per_adapter_s * len(run_count)
            + load_s
        )
        t += dt
        stall += load_s
        active_time[len(run_count)] = active_time.get(len(run_count), 0.0) + dt
        steps += 1
        new_admits = set(map(id, admitted))
        still = []
        for r in running:
            if id(r) in new_admits:  # prefill step emits the first token
                r.first_token = t
                r.remaining -= 1
            else:
                r.remaining -= 1
            if r.remaining <= 0:
                r.finished = t
                run_count[r.adapter] -= 1
                if run_count[r.adapter] == 0:
                    del run_count[r.adapter]
            else:
                still.append(r)
        running = still

    return SimResult(
        cfg, reqs, t, steps, slot_loads, disk_loads, stall, max_active, active_time, max_running
    )


def active_adapter_pmf(rate: float, weights: list[float], residency_s: float) -> list[float]:
    """P(k distinct adapters have a running request), with no max_loras cap.

    M/G/inf: an adapter with popularity w has Poisson(rate*w*T) running requests
    (only the mean residency T matters), so it is active w.p. 1 - exp(-rate*w*T).
    Adapters are independent, so the active count is Poisson-binomial (exact DP).
    """
    pmf = [1.0]
    for w in weights:
        p = 1.0 - math.exp(-rate * w * residency_s)
        nxt = [0.0] * (len(pmf) + 1)
        for k, v in enumerate(pmf):
            nxt[k] += v * (1 - p)
            nxt[k + 1] += v * p
        pmf = nxt
    return pmf


def quantile_from_pmf(pmf: list[float] | dict[int, float], q: float) -> int:
    items = sorted(pmf.items()) if isinstance(pmf, dict) else list(enumerate(pmf))
    total = sum(v for _, v in items)
    acc = 0.0
    for k, v in items:
        acc += v / total
        if acc >= q - 1e-12:
            return k
    return items[-1][0]


def required_max_loras(rate: float, weights: list[float], residency_s: float, q=0.99) -> int:
    """Smallest max_loras that covers the distinct-active-adapter count a fraction q of the time."""
    return max(1, quantile_from_pmf(active_adapter_pmf(rate, weights, residency_s), q))


def pct(xs: list[float], q: float) -> float:
    """Nearest-rank percentile (q in [0, 100])."""
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = max(0, min(len(s) - 1, -(-len(s) * q // 100) - 1))
    return s[int(k)]


def summarize(res: SimResult, head: int = 4) -> dict[str, float]:
    n = res.cfg.n_adapters
    all_t = res.ttfts()
    hot, tail = res.ttfts(range(head)), res.ttfts(range(n // 2, n))
    return {
        "p50": pct(all_t, 50),
        "p99": pct(all_t, 99),
        "max": max(all_t),
        "hot_p99": pct(hot, 99),
        "tail_p50": pct(tail, 50),
        "tail_p99": pct(tail, 99),
        "tok_s": res.tokens / res.sim_time_s,
        "slot_loads": res.slot_loads,
        "disk_loads": res.disk_loads,
        "stall_pct": 100 * res.stall_s / res.sim_time_s,
        "max_active": res.max_active_adapters,
    }


HEADER = (
    f"{'policy':>6} {'loras':>5} {'p50':>6} {'p99':>7} {'max':>7} {'hot p99':>7} "
    f"{'tail p50':>8} {'tail p99':>8} {'tok/s':>6} {'slot':>5} {'disk':>5} {'stall':>6}"
)


def row(res: SimResult) -> str:
    s = summarize(res)
    return (
        f"{res.cfg.policy:>6} {res.cfg.max_loras:>5} {s['p50']:>6.2f} {s['p99']:>7.2f} "
        f"{s['max']:>7.1f} {s['hot_p99']:>7.2f} {s['tail_p50']:>8.2f} {s['tail_p99']:>8.2f} "
        f"{s['tok_s']:>6.0f} {s['slot_loads']:>5} {s['disk_loads']:>5} {s['stall_pct']:>5.1f}%"
    )


def _base(a: argparse.Namespace) -> SimConfig:
    return SimConfig(
        n_adapters=a.adapters, zipf_s=a.zipf, rate=a.rate, duration_s=a.duration,
        max_seqs=a.max_seqs, max_cpu_loras=a.cpu_loras or a.adapters, age_s=a.age,
        seed=a.seed,
    )  # fmt: skip


def _with(cfg: SimConfig, **kw) -> SimConfig:
    return SimConfig(**{**cfg.__dict__, **kw})


def size_report(cfg: SimConfig, q: float = 0.99) -> dict[str, float]:
    """Analytic max_loras sizing vs the uncapped simulation, plus a check run at that size."""
    n = cfg.n_adapters
    free = simulate(_with(cfg, max_loras=n, max_cpu_loras=max(n, cfg.max_cpu_loras)))
    done = [r for r in free.requests if r.finished is not None]
    residency = sum(r.finished - r.admitted for r in done) / len(done)
    pmf = active_adapter_pmf(cfg.rate, zipf_weights(n, cfg.zipf_s), residency)
    need = max(1, quantile_from_pmf(pmf, q))
    sim_mean = sum(k * v for k, v in free.active_time.items()) / sum(free.active_time.values())
    out = {
        "residency_s": residency,
        "mean_analytic": sum(k * v for k, v in enumerate(pmf)),
        "mean_sim": sim_mean,
        "q_analytic": need,
        "q_sim": quantile_from_pmf(free.active_time, q),
        "free_p99": pct(free.ttfts(), 99),
        "free_tok_s": free.tokens / free.sim_time_s,
    }
    for label, L in (("at", need), ("half", max(1, need // 2))):
        res = simulate(_with(cfg, max_loras=L, max_cpu_loras=max(L, cfg.max_cpu_loras)))
        out[f"{label}_L"] = L
        out[f"{label}_p99"] = pct(res.ttfts(), 99)
        out[f"{label}_tok_s"] = res.tokens / res.sim_time_s
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=["sweep", "size"])
    p.add_argument("--adapters", type=int, default=64)
    p.add_argument("--zipf", type=float, default=1.1)
    p.add_argument("--rate", type=float, default=5.0)
    p.add_argument("--rates", type=float, nargs="+", default=[1, 2.5, 5])
    p.add_argument("--duration", type=float, default=600.0)
    p.add_argument("--max-seqs", type=int, default=64)
    p.add_argument("--loras", type=int, nargs="+", default=[4, 8, 16, 32])
    p.add_argument("--cpu-loras", type=int, default=0, help="0 = all adapters fit")
    p.add_argument("--policies", nargs="+", default=["vllm", "aging"])
    p.add_argument("--age", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    base = _base(a)
    if a.cmd == "size":
        print(
            f"{a.adapters} adapters (zipf s={a.zipf}), max_seqs={a.max_seqs}: "
            "distinct adapters running at once, analytic (M/G/inf) vs simulated"
        )
        print(
            f"{'req/s':>5} {'T s':>5} {'mean an':>7} {'mean sim':>8} {'p99 an':>6} "
            f"{'p99 sim':>7} | {'L':>3} {'TTFT p99':>8} {'tok/s':>6} | {'L/2':>3} "
            f"{'TTFT p99':>8} {'tok/s':>6} | {'uncapped p99':>12}"
        )
        for rate in a.rates:
            s = size_report(_with(base, rate=rate))
            print(
                f"{rate:>5g} {s['residency_s']:>5.2f} {s['mean_analytic']:>7.2f} "
                f"{s['mean_sim']:>8.2f} {s['q_analytic']:>6} {s['q_sim']:>7} | "
                f"{s['at_L']:>3} {s['at_p99']:>8.2f} {s['at_tok_s']:>6.0f} | "
                f"{s['half_L']:>3} {s['half_p99']:>8.2f} {s['half_tok_s']:>6.0f} | "
                f"{s['free_p99']:>12.2f}"
            )
        return
    work = make_workload(base)
    cpu_label = "all" if not a.cpu_loras else f"max(max_loras, {a.cpu_loras})"
    print(
        f"{len(work)} requests, {a.adapters} adapters (zipf s={a.zipf}), {a.rate} req/s, "
        f"max_seqs={a.max_seqs}, max_cpu_loras={cpu_label}; TTFT in seconds; "
        "hot = top 4 adapters, tail = least popular half"
    )
    print(HEADER)
    for n in a.loras:
        for pol in a.policies:
            cpu = a.cpu_loras or a.adapters
            cfg = _with(base, max_loras=n, policy=pol, max_cpu_loras=max(n, cpu))
            print(row(simulate(cfg, work)))


if __name__ == "__main__":
    main()
