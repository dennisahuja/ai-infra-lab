"""Multi-LoRA capacity planner: what LoRA slots cost in GPU memory and KV cache.

Models how vLLM (main @ c314ea5) reserves LoRA memory:

* At startup every LoRA-capable linear layer gets stacked A/B buffers for
  ``max_loras`` slots at ``max_lora_rank``, in the base model dtype by default.
  The buffers are sized at the *max* rank, whatever rank the adapters really have.
* Packed layers keep one A per slice. ``qkv_proj`` has 3 slices and
  ``gate_up_proj`` has 2, so per slot and per layer::

      A: n_slices x rank x in        B: sum(slice_out) x rank

* With tensor parallelism, column-parallel layers (qkv, gate_up) shard B but
  replicate A, and row-parallel layers (o, down) shard A but replicate B. Each
  rank therefore holds **more** than 1/tp of the slot memory, unless
  ``--fully-sharded-loras`` is set, which also shards the replicated factor.
* Without ``--lora-target-modules``, every supported module gets buffers, even
  if your adapters only touch attention.

Everything comes out of the same pool as the KV cache, since the buffers exist
before vLLM profiles memory. One more slot or rank step costs KV tokens, and
fewer KV tokens means less concurrency.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

GIB = 1024**3
DTYPE_BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1}
# Ranks vLLM accepts for --max-lora-rank (LoRAConfig.MaxLoRARanks).
VLLM_MAX_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)
# PEFT target_modules names -> packed vLLM module.
PEFT_TO_PACKED = {
    "q_proj": "qkv_proj",
    "k_proj": "qkv_proj",
    "v_proj": "qkv_proj",
    "o_proj": "o_proj",
    "gate_proj": "gate_up_proj",
    "up_proj": "gate_up_proj",
    "down_proj": "down_proj",
}
ALL_LINEAR = tuple(PEFT_TO_PACKED)
ATTN_ONLY = ("q_proj", "k_proj", "v_proj", "o_proj")


@dataclass(frozen=True)
class ModelSpec:
    """Dense decoder dims, as in a Hugging Face config.json."""

    name: str
    hidden: int
    intermediate: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    tied_embeddings: bool = False
    qkv_bias: bool = False

    @property
    def q_out(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_out(self) -> int:
        return self.kv_heads * self.head_dim

    def proj_dims(self) -> dict[str, tuple[int, int]]:
        """(in_features, out_features) of each unpacked projection."""
        h, i = self.hidden, self.intermediate
        return {
            "q_proj": (h, self.q_out),
            "k_proj": (h, self.kv_out),
            "v_proj": (h, self.kv_out),
            "o_proj": (self.q_out, h),
            "gate_proj": (h, i),
            "up_proj": (h, i),
            "down_proj": (i, h),
        }

    def param_count(self) -> int:
        per_layer = sum(a * b for a, b in self.proj_dims().values()) + 2 * self.hidden
        if self.qkv_bias:
            per_layer += self.q_out + 2 * self.kv_out
        embed = self.vocab * self.hidden * (1 if self.tied_embeddings else 2)
        return self.layers * per_layer + embed + self.hidden


# Values from each model's config.json on the Hugging Face Hub.
MODELS = {
    m.name: m
    for m in (
        ModelSpec("llama-3.1-8b", 4096, 14336, 32, 32, 8, 128, 128256),
        ModelSpec("mistral-7b-v0.3", 4096, 14336, 32, 32, 8, 128, 32768),
        ModelSpec("qwen2.5-7b", 3584, 18944, 28, 28, 4, 128, 152064, qkv_bias=True),
        ModelSpec("llama-3.1-70b", 8192, 28672, 80, 64, 8, 128, 128256),
    )
}


def _check_targets(targets: tuple[str, ...]) -> None:
    bad = [t for t in targets if t not in PEFT_TO_PACKED]
    if bad or not targets:
        raise ValueError(f"unknown/empty target modules {bad}; use {ALL_LINEAR}")


def adapter_params(model: ModelSpec, rank: int, targets: tuple[str, ...] = ALL_LINEAR) -> int:
    """Trainable parameters of a PEFT LoRA adapter: r*(in+out) per targeted proj."""
    _check_targets(targets)
    dims = model.proj_dims()
    return model.layers * sum(rank * (dims[t][0] + dims[t][1]) for t in set(targets))


def packed_modules(targets: tuple[str, ...] | None) -> set[str]:
    """vLLM modules that get slot buffers. None == no --lora-target-modules."""
    if targets is None:
        return set(PEFT_TO_PACKED.values())
    _check_targets(targets)
    return {PEFT_TO_PACKED[t] for t in targets}


def slot_elems_per_rank(
    model: ModelSpec,
    max_rank: int,
    tp: int = 1,
    target_modules: tuple[str, ...] | None = None,
    fully_sharded: bool = False,
) -> int:
    """Elements of LoRA A+B buffers ONE slot needs on ONE tensor-parallel rank."""
    if tp < 1:
        raise ValueError("tp must be >= 1")
    d = model.proj_dims()
    # (n_slices, in, slice_outs, column_parallel)
    layout = {
        "qkv_proj": (3, model.hidden, (model.q_out, model.kv_out, model.kv_out), True),
        "o_proj": (1, model.q_out, (model.hidden,), False),
        "gate_up_proj": (2, model.hidden, (d["gate_proj"][1], d["up_proj"][1]), True),
        "down_proj": (1, model.intermediate, (model.hidden,), False),
    }
    total = 0
    for name in packed_modules(target_modules):
        n_slices, fan_in, outs, column = layout[name]
        if column:
            if name == "qkv_proj":
                # Shards whole heads; GQA kv heads are replicated when tp > kv_heads.
                kv = max(1, math.ceil(model.kv_heads / tp)) * model.head_dim
                shard_outs = [math.ceil(model.heads / tp) * model.head_dim, kv, kv]
            else:
                shard_outs = [math.ceil(o / tp) for o in outs]
            a_rank = math.ceil(max_rank / tp) if fully_sharded else max_rank
            a = n_slices * a_rank * fan_in
            b = sum(shard_outs) * max_rank
        else:
            a = max_rank * math.ceil(fan_in / tp)
            b_out = math.ceil(outs[0] / tp) if fully_sharded else outs[0]
            b = b_out * max_rank
        total += a + b
    return total * model.layers


def kv_bytes_per_token(model: ModelSpec, tp: int = 1, kv_dtype: str = "bf16") -> int:
    """K+V bytes per token per rank; kv heads replicate when tp > kv_heads."""
    heads_per_rank = max(1, math.ceil(model.kv_heads / tp))
    return 2 * model.layers * heads_per_rank * model.head_dim * DTYPE_BYTES[kv_dtype]


@dataclass(frozen=True)
class Plan:
    max_loras: int
    max_rank: int
    slot_gib: float  # all slots, per rank
    kv_budget_gib: float  # per rank, after weights + slots + overhead
    kv_tokens: int
    max_seqs: int  # at the given context length
    kv_lost_pct: float  # KV tokens lost vs no LoRA


def plan(
    model: ModelSpec,
    gpu_mem_gib: float,
    max_loras: int,
    max_rank: int,
    *,
    tp: int = 1,
    context_len: int = 4096,
    util: float = 0.90,
    overhead_gib: float = 1.5,
    weight_dtype: str = "bf16",
    lora_dtype: str | None = None,
    kv_dtype: str = "bf16",
    target_modules: tuple[str, ...] | None = None,
    fully_sharded: bool = False,
) -> Plan:
    """KV budget after weights, LoRA slot buffers and runtime overhead (per rank)."""
    if max_rank not in VLLM_MAX_LORA_RANKS:
        raise ValueError(f"vLLM accepts --max-lora-rank in {VLLM_MAX_LORA_RANKS}")
    if max_loras < 0:
        raise ValueError("max_loras must be >= 0")
    lora_bytes = DTYPE_BYTES[lora_dtype or weight_dtype]
    weights = model.param_count() * DTYPE_BYTES[weight_dtype] / tp
    slots = (
        max_loras
        * slot_elems_per_rank(model, max_rank, tp, target_modules, fully_sharded)
        * lora_bytes
    )
    base_budget = gpu_mem_gib * GIB * util - weights - overhead_gib * GIB
    budget = base_budget - slots
    per_tok = kv_bytes_per_token(model, tp, kv_dtype)
    tokens = max(0, int(budget // per_tok))
    base_tokens = max(0, int(base_budget // per_tok))
    return Plan(
        max_loras=max_loras,
        max_rank=max_rank,
        slot_gib=slots / GIB,
        kv_budget_gib=budget / GIB,
        kv_tokens=tokens,
        max_seqs=tokens // context_len,
        kv_lost_pct=100.0 * (base_tokens - tokens) / base_tokens if base_tokens else 0.0,
    )


def _sweep(a: argparse.Namespace, model: ModelSpec) -> None:
    targets = tuple(a.target_modules.split(",")) if a.target_modules else None
    print(
        f"{model.name} on {a.gpu_mem_gib:g} GiB x tp={a.tp}, util={a.util}, "
        f"context={a.context}, targets={'all' if targets is None else ','.join(targets)}"
    )
    print(
        f"{'max_loras':>9} {'rank':>5} {'slots GiB':>10} {'KV tokens':>10} "
        f"{'seqs':>5} {'KV lost':>8}"
    )
    for n in a.loras:
        for r in a.ranks:
            p = plan(
                model, a.gpu_mem_gib, n, r, tp=a.tp, context_len=a.context, util=a.util,
                target_modules=targets, fully_sharded=a.fully_sharded,
            )  # fmt: skip
            print(
                f"{n:>9} {r:>5} {p.slot_gib:>10.2f} {p.kv_tokens:>10,} "
                f"{p.max_seqs:>5} {p.kv_lost_pct:>7.1f}%"
            )


def _tp(a: argparse.Namespace, model: ModelSpec) -> None:
    one = slot_elems_per_rank(model, a.ranks[0], 1)
    print(f"{model.name}, rank {a.ranks[0]}, all modules: LoRA slot memory per rank vs tp")
    print(f"{'tp':>3} {'MiB/slot/rank':>14} {'x of 1/tp':>10} {'fully-sharded MiB':>18}")
    for tp in (1, 2, 4, 8):
        e = slot_elems_per_rank(model, a.ranks[0], tp) * 2
        f = slot_elems_per_rank(model, a.ranks[0], tp, fully_sharded=True) * 2
        print(f"{tp:>3} {e / 2**20:>14.1f} {e / (one * 2 / tp):>10.2f} {f / 2**20:>18.1f}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=["sweep", "tp", "adapter"])
    p.add_argument("--model", choices=sorted(MODELS), default="llama-3.1-8b")
    p.add_argument("--gpu-mem-gib", type=float, default=80)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--util", type=float, default=0.90)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--loras", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    p.add_argument("--ranks", type=int, nargs="+", default=[16, 64])
    p.add_argument("--target-modules", default="", help="comma list, e.g. q_proj,v_proj")
    p.add_argument("--fully-sharded", action="store_true")
    a = p.parse_args(argv)
    model = MODELS[a.model]
    if a.cmd == "sweep":
        _sweep(a, model)
    elif a.cmd == "tp":
        _tp(a, model)
    else:
        print(f"{model.name}: {model.param_count() / 1e9:.2f}B base params")
        for r in a.ranks:
            for name, t in (("all-linear", ALL_LINEAR), ("attn-only", ATTN_ONLY)):
                n = adapter_params(model, r, t)
                print(f"  r={r:<4} {name:<10} {n:>12,} params  {n * 2 / 2**20:8.1f} MiB bf16")


if __name__ == "__main__":
    main()
