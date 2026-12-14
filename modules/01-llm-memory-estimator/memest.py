"""GPU memory and KV-cache estimator for LLM serving.

Answers the first question of any LLM deployment: does this model fit on this GPU,
and how many concurrent sequences can it serve at a given context length?

Memory model (per GPU, with tensor parallelism of degree ``tp``):

    weights  = params * bytes(weight_dtype) / tp
    kv/token = 2 (K and V) * layers * kv_heads * head_dim * bytes(kv_dtype) / tp
    budget   = gpu_mem * gpu_memory_utilization - weights - runtime_overhead
    max_seqs = floor(budget / (kv/token * context_len))

This mirrors how vLLM-style engines size their paged KV-cache pool: weights
are loaded first, a fixed slice is reserved for activations / CUDA graphs /
the CUDA context, and the remainder becomes KV-cache blocks.

Usage:
    python memest.py --model llama-3.1-8b --gpu a100-80 --context 8192
    python memest.py --model llama-3.1-70b --gpu h100-80 --tp 4 --kv-dtype fp8
    python memest.py --model llama-3.1-70b --sweep --context 32768
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

GIB = 1024**3

DTYPE_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float  # parameters, in billions
    layers: int
    attn_heads: int
    kv_heads: int  # < attn_heads for GQA/MQA models
    head_dim: int


@dataclass(frozen=True)
class GPUSpec:
    name: str
    mem_gib: float


MODELS: dict[str, ModelSpec] = {
    m.name: m
    for m in [
        ModelSpec("llama-3.1-8b", 8.03, 32, 32, 8, 128),
        ModelSpec("llama-3.1-70b", 70.6, 80, 64, 8, 128),
        ModelSpec("llama-3.1-405b", 405.8, 126, 128, 8, 128),
        ModelSpec("mistral-7b", 7.24, 32, 32, 8, 128),
        ModelSpec("qwen2.5-7b", 7.62, 28, 28, 4, 128),
        ModelSpec("qwen2.5-72b", 72.7, 80, 64, 8, 128),
        ModelSpec("gemma-2-9b", 9.24, 42, 16, 8, 256),
    ]
}

GPUS: dict[str, GPUSpec] = {
    g.name: g
    for g in [
        GPUSpec("t4", 16),
        GPUSpec("a10g", 24),
        GPUSpec("l4", 24),
        GPUSpec("a100-40", 40),
        GPUSpec("l40s", 48),
        GPUSpec("a100-80", 80),
        GPUSpec("h100-80", 80),
        GPUSpec("h200", 141),
        GPUSpec("b200", 180),
    ]
}


@dataclass(frozen=True)
class Estimate:
    model: str
    gpu: str
    tp: int
    weights_gib: float
    kv_bytes_per_token: float
    kv_gib_per_seq: float
    kv_budget_gib: float
    max_concurrent_seqs: int
    max_tokens_in_cache: int

    @property
    def fits(self) -> bool:
        return self.max_concurrent_seqs >= 1


def kv_bytes_per_token(model: ModelSpec, kv_dtype: str = "bf16", tp: int = 1) -> float:
    """Bytes of K+V cache one token occupies on a single GPU."""
    _check_dtype(kv_dtype)
    if tp < 1:
        raise ValueError("tp must be >= 1")
    # KV heads are sharded across TP ranks, but never below one head per rank:
    # with tp > kv_heads, engines replicate KV heads.
    heads_per_rank = max(model.kv_heads / tp, 1)
    return 2 * model.layers * heads_per_rank * model.head_dim * DTYPE_BYTES[kv_dtype]


def estimate(
    model: ModelSpec,
    gpu: GPUSpec,
    context_len: int,
    weight_dtype: str = "bf16",
    kv_dtype: str = "bf16",
    tp: int = 1,
    gpu_memory_utilization: float = 0.90,
    overhead_gib: float = 1.5,
) -> Estimate:
    """Estimate per-GPU memory usage and KV-cache capacity."""
    _check_dtype(weight_dtype)
    if tp < 1:
        raise ValueError("tp must be >= 1")
    if context_len < 1:
        raise ValueError("context_len must be >= 1")
    if not 0 < gpu_memory_utilization <= 1:
        raise ValueError("gpu_memory_utilization must be in (0, 1]")

    weights = model.params_b * 1e9 * DTYPE_BYTES[weight_dtype] / tp
    per_token = kv_bytes_per_token(model, kv_dtype, tp)
    per_seq = per_token * context_len
    budget = gpu.mem_gib * GIB * gpu_memory_utilization - weights - overhead_gib * GIB
    budget = max(budget, 0.0)

    return Estimate(
        model=model.name,
        gpu=gpu.name,
        tp=tp,
        weights_gib=weights / GIB,
        kv_bytes_per_token=per_token,
        kv_gib_per_seq=per_seq / GIB,
        kv_budget_gib=budget / GIB,
        max_concurrent_seqs=math.floor(budget / per_seq),
        max_tokens_in_cache=math.floor(budget / per_token),
    )


def min_tp_to_fit(model: ModelSpec, gpu: GPUSpec, context_len: int, **kw) -> int | None:
    """Smallest power-of-two TP degree (<= 8) that serves at least one sequence."""
    for tp in (1, 2, 4, 8):
        if estimate(model, gpu, context_len, tp=tp, **kw).fits:
            return tp
    return None


def _check_dtype(dtype: str) -> None:
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"unknown dtype {dtype!r}; choose from {sorted(DTYPE_BYTES)}")


def _fmt(e: Estimate) -> str:
    return (
        f"{e.model} on {e.gpu} (tp={e.tp})\n"
        f"  weights / GPU        : {e.weights_gib:8.2f} GiB\n"
        f"  KV cache / token     : {e.kv_bytes_per_token / 1024:8.1f} KiB\n"
        f"  KV cache / sequence  : {e.kv_gib_per_seq:8.2f} GiB\n"
        f"  KV budget / GPU      : {e.kv_budget_gib:8.2f} GiB\n"
        f"  max tokens in cache  : {e.max_tokens_in_cache:8,d}\n"
        f"  max concurrent seqs  : {e.max_concurrent_seqs:8,d}"
        + ("" if e.fits else "   <-- DOES NOT FIT")
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", choices=sorted(MODELS), default="llama-3.1-8b")
    p.add_argument("--gpu", choices=sorted(GPUS), default="a100-80")
    p.add_argument("--context", type=int, default=8192, help="tokens per sequence")
    p.add_argument("--dtype", choices=sorted(DTYPE_BYTES), default="bf16")
    p.add_argument("--kv-dtype", choices=sorted(DTYPE_BYTES), default="bf16")
    p.add_argument("--tp", type=int, default=1, help="tensor-parallel degree")
    p.add_argument("--util", type=float, default=0.90, help="gpu_memory_utilization")
    p.add_argument("--sweep", action="store_true", help="minimum TP per GPU type")
    a = p.parse_args(argv)

    model = MODELS[a.model]
    kw = dict(weight_dtype=a.dtype, kv_dtype=a.kv_dtype, gpu_memory_utilization=a.util)
    if a.sweep:
        print(f"{a.model} @ {a.context} ctx, weights={a.dtype}, kv={a.kv_dtype}")
        print(f"{'gpu':<10}{'min tp':>8}{'max seqs':>10}")
        for gpu in GPUS.values():
            tp = min_tp_to_fit(model, gpu, a.context, **kw)
            seqs = estimate(model, gpu, a.context, tp=tp, **kw).max_concurrent_seqs if tp else 0
            print(f"{gpu.name:<10}{tp or '-':>8}{seqs:>10,}")
        return 0

    print(_fmt(estimate(model, GPUS[a.gpu], a.context, tp=a.tp, **kw)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
