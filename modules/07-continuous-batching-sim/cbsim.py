"""Discrete-event simulator for LLM serving schedulers.

Compares three ways to batch LLM requests on one GPU replica:

  static      request-level batching: wait for B requests (or a timeout), run
              them as one batch until the *longest* finishes, then admit more.
              KV for prompt + output is reserved up front.
  continuous  iteration-level batching (Orca / vLLM V0 default): sequences join
              and leave the batch every step. Waiting prompts are prefilled in
              a prefill-only step, which stalls every running decode.
  chunked     continuous batching with chunked prefill (Sarathi-Serve / vLLM V1
              style): each step has a token budget; decodes go first, and the
              remaining budget is filled with prefill chunks, so a long prompt
              never stalls decodes for more than one bounded step.

KV cache is paged (fixed-size blocks). When decodes run out of blocks, the
latest-arrived running sequence is preempted and later recomputed.

Step time comes from a roofline model: a step costs
  overhead + max(FLOPs / (peak * MFU), bytes / (HBM bandwidth * MBU))
where bytes = model weights + KV read by every sequence in the step. Defaults
are Llama-3.1-8B in BF16 on an H100 SXM. The model is analytical, not a GPU
measurement; it is there to compare schedulers, not to predict vLLM to the ms.

CLI:
  python cbsim.py costs                 # step-time model: decode batch vs prefill size
  python cbsim.py compare --rate 30     # three policies at one arrival rate
  python cbsim.py sweep                 # rate sweep: SLO attainment and max sustainable rate
  python cbsim.py batch                 # offline: max_num_seqs vs throughput and TPOT
  python cbsim.py chunk --rate 30       # chunk token budget vs TTFT / TPOT / stalls
"""

from __future__ import annotations

import argparse
import math
import random
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- cost model


@dataclass(frozen=True)
class CostModel:
    """Roofline step-time model. Defaults: Llama-3.1-8B, BF16, H100 SXM 80GB."""

    n_params: float = 8.03e9
    bytes_per_param: float = 2.0
    n_layers: int = 32
    hidden: int = 4096  # n_heads * head_dim (query side), for attention FLOPs
    kv_heads: int = 8
    head_dim: int = 128
    kv_bytes_per_elem: float = 2.0
    peak_flops: float = 989e12  # H100 SXM dense BF16
    mem_bw: float = 3.35e12  # H100 SXM HBM3, bytes/s
    mfu: float = 0.5  # achievable fraction of peak FLOPs
    mbu: float = 0.8  # achievable fraction of peak bandwidth
    overhead_s: float = 0.001  # scheduler + sampling + launch, per step

    @property
    def kv_bytes_per_token(self) -> float:
        # K and V, every layer, every KV head (GQA shares them across query heads).
        return 2 * self.n_layers * self.kv_heads * self.head_dim * self.kv_bytes_per_elem

    @property
    def weight_bytes(self) -> float:
        return self.n_params * self.bytes_per_param

    def step_time(self, prefill: Sequence[tuple[int, int]], decode_ctx: Sequence[int]) -> float:
        """prefill: (tokens_already_cached, chunk_tokens) per sequence;
        decode_ctx: tokens already cached, per decoding sequence."""
        if not prefill and not decode_ctx:
            return 0.0
        return self.overhead_s + max(self.roofline(prefill, decode_ctx))

    def roofline(
        self, prefill: Sequence[tuple[int, int]], decode_ctx: Sequence[int]
    ) -> tuple[float, float]:
        """(compute time, memory time) of one step, without overhead."""
        attn = 4 * self.n_layers * self.hidden  # FLOPs per (new token, context token) pair
        flops = 0.0
        kv_tokens = 0
        for c0, n in prefill:
            flops += 2 * self.n_params * n + attn * (n * c0 + n * (n + 1) / 2)
            kv_tokens += c0 + n
        for c in decode_ctx:
            flops += 2 * self.n_params + attn * (c + 1)
            kv_tokens += c + 1
        t_compute = flops / (self.peak_flops * self.mfu)
        t_memory = (self.weight_bytes + kv_tokens * self.kv_bytes_per_token) / (
            self.mem_bw * self.mbu
        )
        return t_compute, t_memory

    def ridge_batch(self) -> float:
        """Decode batch size where a step turns compute-bound (ignoring KV reads)."""
        per_token_compute = 2 * self.n_params / (self.peak_flops * self.mfu)
        weights_time = self.weight_bytes / (self.mem_bw * self.mbu)
        return weights_time / per_token_compute

    def kv_capacity_tokens(self, kv_gb: float) -> int:
        return int(kv_gb * 1e9 // self.kv_bytes_per_token)


# --------------------------------------------------------------------------- workload


@dataclass
class Request:
    id: int
    arrival: float
    prompt_len: int
    output_len: int
    # engine state
    computed: int = 0  # tokens whose KV is in cache
    generated: int = 0  # output tokens emitted
    blocks: int = 0
    prefilling: bool = True
    prefill_target: int = 0
    preemptions: int = 0
    first_token: float | None = None
    last_token: float | None = None
    max_itl: float = 0.0
    finish: float | None = None

    def __post_init__(self) -> None:
        if self.prompt_len < 1 or self.output_len < 1:
            raise ValueError("prompt_len and output_len must be >= 1")
        self.prefill_target = self.prompt_len

    @property
    def ttft(self) -> float:
        assert self.first_token is not None
        return self.first_token - self.arrival

    @property
    def tpot(self) -> float:
        """Mean time per output token after the first (0 for 1-token outputs)."""
        assert self.finish is not None and self.first_token is not None
        if self.output_len == 1:
            return 0.0
        return (self.finish - self.first_token) / (self.output_len - 1)

    @property
    def e2e(self) -> float:
        assert self.finish is not None
        return self.finish - self.arrival


def make_workload(
    n: int,
    rate: float,
    seed: int = 0,
    prompt_median: int = 512,
    output_median: int = 128,
    sigma: float = 0.8,
    max_prompt: int = 4096,
    max_output: int = 1024,
) -> list[Request]:
    """Poisson arrivals (rate req/s; rate <= 0 means all at t=0) with lognormal
    prompt/output lengths, clipped. Deterministic for a given seed."""
    rng = random.Random(seed)
    t = 0.0
    reqs = []
    for i in range(n):
        if rate > 0:
            t += rng.expovariate(rate)
        p = min(max_prompt, max(16, round(rng.lognormvariate(math.log(prompt_median), sigma))))
        o = min(max_output, max(1, round(rng.lognormvariate(math.log(output_median), sigma))))
        reqs.append(Request(i, t, p, o))
    return reqs


# --------------------------------------------------------------------------- engine


@dataclass
class Plan:
    prefill: list[tuple[Request, int]] = field(default_factory=list)
    decode: list[Request] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.prefill or self.decode)

    @property
    def tokens(self) -> int:
        return sum(n for _, n in self.prefill) + len(self.decode)


@dataclass
class StepLog:
    start: float
    duration: float
    prefill_tokens: int
    decode_seqs: int
    kv_blocks_used: int


class Engine:
    """Owns the clock, queues and the paged KV cache. A Policy decides what
    runs in each step."""

    def __init__(self, cost: CostModel, kv_capacity_tokens: int, block_size: int = 16) -> None:
        self.cost = cost
        self.block_size = block_size
        self.total_blocks = kv_capacity_tokens // block_size
        self.free_blocks = self.total_blocks
        self.t = 0.0
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.steps: list[StepLog] = []
        self.preemptions = 0

    # -- KV cache ------------------------------------------------------------
    def blocks_for(self, tokens: int) -> int:
        return -(-tokens // self.block_size)

    def extra_blocks(self, req: Request, new_computed: int) -> int:
        return max(0, self.blocks_for(new_computed) - req.blocks)

    def try_alloc(self, req: Request, new_computed: int, reserve: int = 0) -> bool:
        need = self.extra_blocks(req, new_computed)
        if need > self.free_blocks - reserve:
            return False
        self.free_blocks -= need
        req.blocks += need
        return True

    def free(self, req: Request) -> None:
        self.free_blocks += req.blocks
        req.blocks = 0

    def preempt(self, req: Request) -> None:
        """Recompute-style preemption: drop the KV, re-queue at the front. On
        readmission the prompt *and* the tokens generated so far are prefilled."""
        self.running.remove(req)
        self.free(req)
        req.computed = 0
        req.prefilling = True
        req.prefill_target = req.prompt_len + req.generated
        req.preemptions += 1
        self.preemptions += 1
        self.waiting.appendleft(req)

    def ensure_decode_capacity(self, decoders: list[Request]) -> list[Request]:
        """Allocate one more token of KV for every decoder, preempting the
        latest-arrived running sequence until it fits."""
        while True:
            need = sum(self.extra_blocks(r, r.computed + 1) for r in decoders)
            if need <= self.free_blocks:
                for r in decoders:
                    self.try_alloc(r, r.computed + 1)
                return decoders
            victim = max(self.running, key=lambda r: (r.arrival, r.id))
            if len(self.running) == 1:
                raise RuntimeError("KV capacity too small for a single sequence")
            self.preempt(victim)
            decoders = [r for r in decoders if r is not victim]

    # -- main loop -----------------------------------------------------------
    def run(self, requests: Sequence[Request], policy: Policy) -> SimResult:
        cap_tokens = self.total_blocks * self.block_size
        for r in requests:
            if r.prompt_len + r.output_len > cap_tokens:
                raise ValueError(f"request {r.id} needs more KV than the whole cache")
        pending = deque(sorted(requests, key=lambda r: (r.arrival, r.id)))
        done: list[Request] = []
        n = len(requests)
        while len(done) < n:
            while pending and pending[0].arrival <= self.t:
                self.waiting.append(pending.popleft())
            plan = policy.schedule(self)
            if not plan:
                wake = [pending[0].arrival] if pending else []
                w = policy.wake_time(self)
                if w is not None:
                    wake.append(w)
                if not wake:
                    raise RuntimeError("scheduler deadlock: nothing runnable and nothing pending")
                self.t = max(self.t, min(wake))
                continue
            dt = self.cost.step_time(
                [(r.computed, k) for r, k in plan.prefill], [r.computed for r in plan.decode]
            )
            self.steps.append(
                StepLog(
                    self.t,
                    dt,
                    sum(k for _, k in plan.prefill),
                    len(plan.decode),
                    self.total_blocks - self.free_blocks,
                )
            )
            self.t += dt
            emitted: list[Request] = []
            for r, k in plan.prefill:
                r.computed += k
                if r.computed == r.prefill_target:
                    r.prefilling = False
                    emitted.append(r)
            for r in plan.decode:
                r.computed += 1
                emitted.append(r)
            for r in emitted:
                r.generated += 1
                if r.first_token is None:
                    r.first_token = self.t
                else:
                    assert r.last_token is not None
                    r.max_itl = max(r.max_itl, self.t - r.last_token)
                r.last_token = self.t
                if r.generated == r.output_len:
                    r.finish = self.t
                    self.running.remove(r)
                    self.free(r)
                    done.append(r)
            policy.after_step(self)
        return SimResult(
            policy.name, sorted(done, key=lambda r: r.id), self.steps, self.preemptions
        )


# --------------------------------------------------------------------------- policies


class Policy:
    name = "base"

    def schedule(self, eng: Engine) -> Plan:  # pragma: no cover - interface
        raise NotImplementedError

    def wake_time(self, eng: Engine) -> float | None:
        return None

    def after_step(self, eng: Engine) -> None:
        pass


class StaticBatching(Policy):
    """Request-level batching with a fill timeout. KV for prompt + output is
    reserved at admission (real systems reserve max_tokens, which is worse)."""

    name = "static"

    def __init__(self, batch_size: int = 32, max_wait_s: float = 0.05) -> None:
        self.batch_size = batch_size
        self.max_wait_s = max_wait_s

    def schedule(self, eng: Engine) -> Plan:
        if not eng.running:
            if not eng.waiting:
                return Plan()
            full = len(eng.waiting) >= self.batch_size
            # Same expression as wake_time(): `t - arrival >= wait` can be False at
            # t == arrival + wait because of float rounding, and would spin forever.
            timed_out = eng.t >= eng.waiting[0].arrival + self.max_wait_s
            if not (full or timed_out):
                return Plan()
            while eng.waiting and len(eng.running) < self.batch_size:
                r = eng.waiting[0]
                if not eng.try_alloc(r, r.prompt_len + r.output_len):
                    break
                eng.running.append(eng.waiting.popleft())
            return Plan(prefill=[(r, r.prefill_target) for r in eng.running])
        # Finished sequences leave, but their slots stay empty until the batch drains.
        return Plan(decode=list(eng.running))

    def wake_time(self, eng: Engine) -> float | None:
        if eng.waiting and not eng.running:
            return eng.waiting[0].arrival + self.max_wait_s
        return None


class ContinuousBatching(Policy):
    """Iteration-level batching with prefill-prioritised steps: if anything can
    be admitted, run a prefill-only step; otherwise a decode step."""

    name = "continuous"

    def __init__(
        self, max_num_seqs: int = 256, max_batched_tokens: int = 8192, watermark: float = 0.01
    ) -> None:
        self.max_num_seqs = max_num_seqs
        self.max_batched_tokens = max_batched_tokens
        self.watermark = watermark

    def schedule(self, eng: Engine) -> Plan:
        reserve = int(self.watermark * eng.total_blocks)
        plan = Plan()
        budget = self.max_batched_tokens
        while eng.waiting and len(eng.running) < self.max_num_seqs:
            r = eng.waiting[0]
            n = r.prefill_target
            if plan.prefill and n > budget:
                break
            if not eng.try_alloc(r, n, reserve):
                break
            eng.running.append(eng.waiting.popleft())
            plan.prefill.append((r, n))
            budget -= n
        if plan:
            return plan
        decoders = [r for r in eng.running if not r.prefilling]
        if decoders:
            plan.decode = eng.ensure_decode_capacity(decoders)
        return plan


class ChunkedPrefill(Policy):
    """Decode-first mixed batches under a per-step token budget."""

    name = "chunked"

    def __init__(
        self, max_num_seqs: int = 256, token_budget: int = 512, watermark: float = 0.01
    ) -> None:
        if token_budget < 1:
            raise ValueError("token_budget must be >= 1")
        self.max_num_seqs = max_num_seqs
        self.token_budget = token_budget
        self.watermark = watermark

    def schedule(self, eng: Engine) -> Plan:
        while True:
            plan = self._schedule(eng)
            if plan or not eng.running:
                return plan
            # Every running sequence is a partial prefill that can't get blocks:
            # free the latest one so the others can finish.
            if len(eng.running) == 1:
                raise RuntimeError("KV capacity too small for a single sequence")
            eng.preempt(max(eng.running, key=lambda r: (r.arrival, r.id)))

    def _schedule(self, eng: Engine) -> Plan:
        reserve = int(self.watermark * eng.total_blocks)
        plan = Plan()
        decoders = [r for r in eng.running if not r.prefilling]
        if decoders:
            # More decoders than budget: the oldest ones run this step.
            decoders = sorted(decoders, key=lambda r: (r.arrival, r.id))[: self.token_budget]
            plan.decode = eng.ensure_decode_capacity(decoders)
        budget = self.token_budget - len(plan.decode)
        # Continue partially prefilled sequences first (FCFS), then admit new ones.
        for r in sorted((r for r in eng.running if r.prefilling), key=lambda r: (r.arrival, r.id)):
            if budget <= 0:
                break
            k = min(budget, r.prefill_target - r.computed)
            if not eng.try_alloc(r, r.computed + k):
                break
            plan.prefill.append((r, k))
            budget -= k
        while budget > 0 and eng.waiting and len(eng.running) < self.max_num_seqs:
            r = eng.waiting[0]
            k = min(budget, r.prefill_target - r.computed)
            if not eng.try_alloc(r, r.computed + k, reserve):
                break
            eng.running.append(eng.waiting.popleft())
            plan.prefill.append((r, k))
            budget -= k
        return plan


# --------------------------------------------------------------------------- results


def percentile(xs: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not xs:
        raise ValueError("percentile of empty sequence")
    s = sorted(xs)
    pos = (len(s) - 1) * q / 100
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


@dataclass(frozen=True)
class SLO:
    ttft_s: float = 1.0
    tpot_s: float = 0.050

    def met(self, r: Request) -> bool:
        return r.ttft <= self.ttft_s and r.tpot <= self.tpot_s


@dataclass
class SimResult:
    policy: str
    requests: list[Request]
    steps: list[StepLog]
    preemptions: int

    @property
    def makespan(self) -> float:
        start = min(r.arrival for r in self.requests)
        return max(r.finish for r in self.requests if r.finish is not None) - start

    @property
    def output_tokens(self) -> int:
        return sum(r.output_len for r in self.requests)

    @property
    def throughput(self) -> float:
        """Output tokens per second over the whole run."""
        return self.output_tokens / self.makespan

    def attainment(self, slo: SLO) -> float:
        return sum(slo.met(r) for r in self.requests) / len(self.requests)

    def mean_decode_batch(self) -> float:
        d = [s.decode_seqs for s in self.steps if s.decode_seqs]
        return sum(d) / len(d) if d else 0.0

    def summary(self, slo: SLO) -> dict[str, float]:
        ttft = [r.ttft for r in self.requests]
        tpot = [r.tpot for r in self.requests if r.output_len > 1]
        itl = [r.max_itl for r in self.requests if r.output_len > 1]
        return {
            "throughput": self.throughput,
            "ttft_p50": percentile(ttft, 50),
            "ttft_p99": percentile(ttft, 99),
            "tpot_p50": percentile(tpot, 50),
            "tpot_p99": percentile(tpot, 99),
            "max_itl_p99": percentile(itl, 99),
            "attainment": self.attainment(slo),
            "ttft_miss": sum(r.ttft > slo.ttft_s for r in self.requests) / len(self.requests),
            "tpot_miss": sum(r.tpot > slo.tpot_s for r in self.requests) / len(self.requests),
            "mean_batch": self.mean_decode_batch(),
            "preemptions": float(self.preemptions),
        }


def simulate(
    requests: Sequence[Request],
    policy: Policy,
    cost: CostModel | None = None,
    kv_capacity_tokens: int | None = None,
    block_size: int = 16,
) -> SimResult:
    """Run a fresh copy of the workload through one policy."""
    cost = cost or CostModel()
    cap = kv_capacity_tokens if kv_capacity_tokens is not None else cost.kv_capacity_tokens(40)
    fresh = [Request(r.id, r.arrival, r.prompt_len, r.output_len) for r in requests]
    return Engine(cost, cap, block_size).run(fresh, policy)


def default_policies(batch: int = 256, static_batch: int = 32, chunk: int = 512) -> list[Policy]:
    return [
        StaticBatching(batch_size=static_batch),
        ContinuousBatching(max_num_seqs=batch),
        ChunkedPrefill(max_num_seqs=batch, token_budget=chunk),
    ]


def chunked_equilibrium_batch(token_budget: int, mean_prompt: float, mean_output: float) -> float:
    """Steady-state decode batch under chunked prefill when the queue never empties.

    Each step, B decodes use B tokens and the rest of the budget prefills new
    prompts, so sequences arrive at (budget - B) / p per step. Each lives for
    o - 1 decode steps (the first token comes from prefill), so they leave at
    B / (o - 1) per step. Setting the flows equal gives
        B* = budget * (o - 1) / (p + o - 1).
    Above B*, raising max_num_seqs does nothing: the token budget is the cap.
    """
    return token_budget * (mean_output - 1) / (mean_prompt + mean_output - 1)


def max_sustainable_rate(
    rates: Sequence[float], attainments: Sequence[float], target: float = 0.9
) -> float | None:
    """Highest rate such that it and every lower rate meet the attainment target."""
    best = None
    for rate, a in sorted(zip(rates, attainments, strict=True)):
        if a < target:
            break
        best = rate
    return best


# --------------------------------------------------------------------------- CLI


def _row(name: str, s: dict[str, float]) -> str:
    return (
        f"{name:<12} {s['throughput']:>8.0f} {s['ttft_p50'] * 1e3:>8.0f} "
        f"{s['ttft_p99'] * 1e3:>8.0f} {s['tpot_p50'] * 1e3:>7.1f} {s['tpot_p99'] * 1e3:>7.1f} "
        f"{s['max_itl_p99'] * 1e3:>8.0f} {s['mean_batch']:>6.1f} {s['attainment'] * 100:>6.1f}% "
        f"{s['ttft_miss'] * 100:>5.1f}% {s['tpot_miss'] * 100:>5.1f}%"
    )


HEADER = (
    f"{'policy':<12} {'tok/s':>8} {'TTFT50':>8} {'TTFT99':>8} {'TPOT50':>7} {'TPOT99':>7} "
    f"{'ITLmax99':>8} {'batch':>6} {'SLO ok':>7} {'TTFT✗':>6} {'TPOT✗':>6}\n"
    f"{'':<12} {'':>8} {'ms':>8} {'ms':>8} {'ms':>7} {'ms':>7} {'ms':>8}"
)


def cmd_costs(a: argparse.Namespace) -> None:
    c = CostModel()
    print(
        f"Llama-3.1-8B BF16 on H100 SXM: weights {c.weight_bytes / 1e9:.1f} GB, "
        f"KV {c.kv_bytes_per_token / 1024:.0f} KiB/token, "
        f"40 GB KV = {c.kv_capacity_tokens(40):,} tokens"
    )
    print(f"decode ridge point (weights only): batch ~{c.ridge_batch():.0f}\n")
    print("decode step, every sequence at 1024 tokens of context")
    print(f"{'batch':>6} {'step ms':>8} {'tok/s':>8} {'bound by':>9}")
    for b in (1, 8, 32, 64, 128, 256, 512):
        t = c.step_time([], [1024] * b)
        tc, tm = c.roofline([], [1024] * b)
        bound = "compute" if tc > tm else "memory"
        print(f"{b:>6} {t * 1e3:>8.2f} {b / t:>8.0f} {bound:>9}")
    print("\nprefill-only step, one prompt from an empty cache")
    print(f"{'tokens':>6} {'step ms':>8} {'tok/s':>8}")
    for n in (128, 512, 2048, 4096, 8192):
        t = c.step_time([(0, n)], [])
        print(f"{n:>6} {t * 1e3:>8.2f} {n / t:>8.0f}")


def cmd_compare(a: argparse.Namespace) -> None:
    reqs = make_workload(a.n, a.rate, a.seed)
    slo = SLO(a.ttft_slo, a.tpot_slo)
    mean_p = sum(r.prompt_len for r in reqs) / len(reqs)
    mean_o = sum(r.output_len for r in reqs) / len(reqs)
    print(
        f"{a.n} requests, Poisson {a.rate:g} req/s, mean prompt {mean_p:.0f}, "
        f"mean output {mean_o:.0f} tokens; SLO TTFT<={a.ttft_slo * 1e3:.0f}ms "
        f"TPOT<={a.tpot_slo * 1e3:.0f}ms\n"
    )
    print(HEADER)
    for p in default_policies(a.batch, a.static_batch, a.chunk):
        res = simulate(reqs, p, kv_capacity_tokens=CostModel().kv_capacity_tokens(a.kv_gb))
        print(_row(p.name, res.summary(slo)))


def cmd_sweep(a: argparse.Namespace) -> None:
    slo = SLO(a.ttft_slo, a.tpot_slo)
    rates = [float(x) for x in a.rates.split(",")]
    cap = CostModel().kv_capacity_tokens(a.kv_gb)
    print(
        f"{a.n} requests per point; SLO attainment = share of requests with "
        f"TTFT<={a.ttft_slo * 1e3:.0f}ms and TPOT<={a.tpot_slo * 1e3:.0f}ms\n"
    )
    names = [p.name for p in default_policies()]
    print(f"{'rate':>5} " + " ".join(f"{n + ' ok / TTFT99':>24}" for n in names))
    att: dict[str, list[float]] = {n: [] for n in names}
    for rate in rates:
        reqs = make_workload(a.n, rate, a.seed)
        cells = []
        for p in default_policies(a.batch, a.static_batch, a.chunk):
            s = simulate(reqs, p, kv_capacity_tokens=cap).summary(slo)
            att[p.name].append(s["attainment"])
            cells.append(f"{s['attainment'] * 100:>6.1f}% / {s['ttft_p99']:>7.2f}s")
        print(f"{rate:>5g} " + " ".join(f"{c:>24}" for c in cells))
    print(f"\nmax sustainable rate (>= {a.target * 100:.0f}% attainment at it and below):")
    for n in names:
        m = max_sustainable_rate(rates, att[n], a.target)
        print(f"  {n:<11} {'none' if m is None else f'{m:g} req/s'}")


def cmd_batch(a: argparse.Namespace) -> None:
    reqs = make_workload(a.n, 0, a.seed)
    slo = SLO(a.ttft_slo, a.tpot_slo)
    cap = CostModel().kv_capacity_tokens(a.kv_gb)
    print(f"offline: {a.n} requests all queued at t=0, KV {a.kv_gb:g} GB\n")
    print(f"{'':>12} {'------ continuous ------':>32}   {f'------ chunked {a.chunk} ------':>31}")
    print(
        f"{'max_num_seqs':>12} {'tok/s':>7} {'TPOT50':>7} {'TPOT99':>7} {'batch':>6} "
        f"{'preempt':>7}  {'tok/s':>7} {'TPOT50':>7} {'TPOT99':>7} {'batch':>6}"
    )
    for b in (1, 4, 16, 32, 64, 128, 256, 512):
        res = simulate(reqs, ContinuousBatching(max_num_seqs=b), kv_capacity_tokens=cap)
        s = res.summary(slo)
        ch = simulate(reqs, ChunkedPrefill(b, a.chunk), kv_capacity_tokens=cap).summary(slo)
        print(
            f"{b:>12} {s['throughput']:>7.0f} {s['tpot_p50'] * 1e3:>7.1f} "
            f"{s['tpot_p99'] * 1e3:>7.1f} {s['mean_batch']:>6.1f} {res.preemptions:>7}  "
            f"{ch['throughput']:>7.0f} {ch['tpot_p50'] * 1e3:>7.1f} {ch['tpot_p99'] * 1e3:>7.1f} "
            f"{ch['mean_batch']:>6.1f}"
        )
    mp = sum(r.prompt_len for r in reqs) / len(reqs)
    mo = sum(r.output_len for r in reqs) / len(reqs)
    eq = chunked_equilibrium_batch(a.chunk, mp, mo)
    print(f"(TPOT in ms) chunked steady-state batch B* = {a.chunk}*(o-1)/(p+o-1) = {eq:.1f}")


def cmd_chunk(a: argparse.Namespace) -> None:
    reqs = make_workload(a.n, a.rate, a.seed)
    slo = SLO(a.ttft_slo, a.tpot_slo)
    cap = CostModel().kv_capacity_tokens(a.kv_gb)
    print(f"{a.n} requests, Poisson {a.rate:g} req/s\n")
    print(HEADER)
    res = simulate(reqs, ContinuousBatching(max_num_seqs=a.batch), kv_capacity_tokens=cap)
    print(_row("no chunking", res.summary(slo)))
    for budget in (128, 256, 512, 1024, 2048, 4096):
        p = ChunkedPrefill(max_num_seqs=a.batch, token_budget=budget)
        print(_row(f"chunk {budget}", simulate(reqs, p, kv_capacity_tokens=cap).summary(slo)))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser, n: int, rate: float | None = None) -> None:
        p.add_argument("--n", type=int, default=n)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--batch", type=int, default=256, help="max_num_seqs")
        p.add_argument("--static-batch", type=int, default=32)
        p.add_argument("--chunk", type=int, default=512, help="chunked-prefill token budget")
        p.add_argument("--kv-gb", type=float, default=40.0)
        p.add_argument("--ttft-slo", type=float, default=1.0)
        p.add_argument("--tpot-slo", type=float, default=0.050)
        if rate is not None:
            p.add_argument("--rate", type=float, default=rate)

    sub.add_parser("costs", help="step-time model table")
    common(sub.add_parser("compare", help="three policies at one rate"), 1000, 30.0)
    s = sub.add_parser("sweep", help="rate sweep and max sustainable rate")
    common(s, 1000)
    s.add_argument("--rates", default="4,8,12,16,20,24,26,28,30,32,36,40")
    s.add_argument("--target", type=float, default=0.9)
    common(sub.add_parser("batch", help="offline max_num_seqs sweep"), 1000)
    common(sub.add_parser("chunk", help="chunk budget sweep"), 1000, 30.0)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    {
        "costs": cmd_costs,
        "compare": cmd_compare,
        "sweep": cmd_sweep,
        "batch": cmd_batch,
        "chunk": cmd_chunk,
    }[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
