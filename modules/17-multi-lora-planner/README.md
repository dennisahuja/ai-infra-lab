# 17 · Multi-LoRA planner

**Question it answers:** *We have 64 fine-tuned LoRA adapters on one Llama-3.1-8B
base model. How should we set `--max-loras`, `--max-lora-rank` and
`--max-cpu-loras`, what do the settings cost in KV cache, and when does sharing
one deployment stop working?*

Most planning stops at "an adapter is 80 MiB, an H100 has 80 GiB, so hundreds
fit." Memory is rarely the problem. The scheduler is. On a seeded workload
(64 adapters, Zipf popularity, 5 req/s on one replica with `max_seqs=64`):

| finding | number |
|---------|--------|
| `--max-loras` sized to the analytic p99 of concurrently active adapters (22) | p99 TTFT **0.31 s**, the same as an uncapped server (0.30 s) |
| half of that (11) | p99 TTFT **30.44 s** (~100×), while tok/s **barely moves** (1001 vs 1003) |
| `--max-cpu-loras` left at its default (= `max_loras`) | every slot swap becomes a disk load: p99 **4.31 s**, **32%** of wall time stalled* |
| one r=128 adapter forces `--max-lora-rank 128` on all 22 slots | KV cache lost **3.1% → 24.8%** |
| Llama-3.1-70B, TP=4, 22 slots at r=64 | **46.5%** of KV lost; `--fully-sharded-loras` cuts that to **22.5%** |

\*The size of the stall depends on the assumed 0.25 s disk load per adapter (a parameter). The
fact that every swap hits disk follows directly from the LRU sizes.

Source: [`lora_plan.py`](lora_plan.py) (memory), [`lora_sched_sim.py`](lora_sched_sim.py)
(scheduling). Tests: [`test_lora_plan.py`](test_lora_plan.py),
[`test_lora_sched_sim.py`](test_lora_sched_sim.py). Standard library only.

> **Build vs reuse.** Serve with vLLM's multi-LoRA support (or SGLang / LoRAX /
> TGI). This module doesn't serve anything. It is the capacity model you need
> *before* picking those three flags, because vLLM pre-allocates everything at
> startup and the defaults (`max_loras=1`, `max_cpu_loras=max_loras`) suit a demo,
> not a fleet. The memory layout and scheduler rules below come from vLLM
> `main` @ `c314ea5` (2026-12-31).

## Approach

### 1. What a slot costs (verified against vLLM source)

A PEFT adapter of rank *r* adds `r·(in + out)` parameters per targeted projection.
For Llama-3.1-8B with all linear layers at r=16, that is **41,943,040**, the
number PEFT prints, or 80 MiB in bf16.

vLLM doesn't store adapters at their own size. At startup every LoRA-capable layer
allocates stacked buffers (`vllm/lora/layers/base_linear.py`, `create_lora_weights`):

```
lora_a: n_slices × [max_loras, 1, max_lora_rank, in]
lora_b: n_slices × [max_loras, 1, slice_out, max_lora_rank]      dtype = base model dtype
```

Consequences:

- **Size is set by the max rank.** If one adapter is r=128, every slot is r=128, even
  the slots holding r=8 adapters. `--max-lora-rank` only accepts
  `1, 8, 16, 32, 64, 128, 256, 320, 512`.
- **Packed layers keep one A per slice.** `qkv_proj` has 3 slices and `gate_up_proj`
  has 2. At TP=1, a slot therefore equals a max-rank all-linear adapter exactly,
  and the tests assert this for every preset.
- **All supported modules get buffers** unless `--lora-target-modules` is set.
  Attention-only adapters still pay for MLP buffers, which are about two thirds of the total (67.5% on Llama-3.1-8B).
  Targeting `q_proj` alone allocates the whole packed `qkv_proj`.
- **TP does not divide slot memory by `tp`.** Column-parallel layers (qkv, gate_up)
  shard B and replicate A. Row-parallel layers (o, down) shard A and replicate B. So
  per rank you hold `1/tp` of the slot plus a full copy of each replicated factor.
  `--fully-sharded-loras` shards those too. The identity
  `tp × per_rank = tp1_total + (tp−1) × replicated` is tested.
- The buffers exist before vLLM profiles memory, so they come straight out of the KV-cache pool:

```
kv_budget = gpu_mem × util − weights/tp − overhead − max_loras × slot_bytes_per_rank
```

Weights, KV-per-token, overhead (1.5 GiB) and `util` follow module 01.

### 2. How many slots you need (the part that matters)

vLLM v1's scheduler (`vllm/v1/core/sched/scheduler.py`) keeps the set of adapters
that have a **running** request. When that set is full, a waiting request for any
other adapter is **skipped**, and later requests are still considered. There is no
aging. A slot frees up only when *all* running requests of its adapter finish, so
`max_loras` caps how much of your traffic can be in the batch at once.

So `max_loras` should cover the number of distinct adapters that are active at the
same time. With Poisson arrivals, adapter *k* with popularity *w_k* has a
Poisson(λ·w_k·T) number of running requests (M/G/∞, where only the mean residency
*T* matters). It is therefore active with probability

```
p_k = 1 − exp(−λ · w_k · T)
```

The adapters are independent, so the number of active adapters is
Poisson-binomial. An exact O(n²) DP gives its full distribution, and you pick the
quantile you want to cover (default p99). The tests check the DP against brute-force
enumeration.

### 3. Simulation

`lora_sched_sim.py` replays the scheduler at step level, with continuous batching,
`max_seqs`, the skip rule, a GPU slot LRU (`max_loras`) and a CPU LRU
(`max_cpu_loras`). Adapter loads run inside the worker step (`set_active_adapters
→ _apply_adapters → _load_adapter`), so **a cold load stalls the whole batch**.
Step time is `base + per_seq·running + load stalls`.

These timing constants are **model parameters, not measurements**. Calibrate them with
module 03 before trusting absolute seconds. The policy comparisons and the sizing
rule don't depend on them.

It also implements an **aging** policy as a candidate fix. Once the oldest blocked
request has waited `age_s`, the running adapter with the fewest running requests
stops admitting work, drains, and hands its slot to that request.

## Usage

```bash
uv run python modules/17-multi-lora-planner/lora_plan.py sweep --loras 8 22 --ranks 16 64
uv run python modules/17-multi-lora-planner/lora_plan.py tp --model llama-3.1-70b
uv run python modules/17-multi-lora-planner/lora_sched_sim.py size --rates 1 2.5 5
uv run python modules/17-multi-lora-planner/lora_sched_sim.py sweep --loras 8 16 22
```

Real output from the run used for this README:

```console
$ uv run python modules/17-multi-lora-planner/lora_plan.py adapter --ranks 16 64
llama-3.1-8b: 8.03B base params
  r=16   all-linear   41,943,040 params      80.0 MiB bf16
  r=16   attn-only    13,631,488 params      26.0 MiB bf16
  r=64   all-linear  167,772,160 params     320.0 MiB bf16
  r=64   attn-only    54,525,952 params     104.0 MiB bf16
```

```console
$ uv run python modules/17-multi-lora-planner/lora_plan.py sweep --loras 1 8 22 32 --ranks 16 64 128
llama-3.1-8b on 80 GiB x tp=1, util=0.9, context=4096, targets=all
max_loras  rank  slots GiB  KV tokens  seqs  KV lost
        1    16       0.08    454,363   110     0.1%
        1    64       0.31    452,443   110     0.6%
        1   128       0.62    449,883   109     1.1%
        8    16       0.62    449,883   109     1.1%
        8    64       2.50    434,523   106     4.5%
        8   128       5.00    414,043   101     9.0%
       22    16       1.72    440,923   107     3.1%
       22    64       6.88    398,683    97    12.4%
       22   128      13.75    342,363    83    24.8%
       32    16       2.50    434,523   106     4.5%
       32    64      10.00    373,083    91    18.0%
       32   128      20.00    291,163    71    36.0%
```

```console
$ uv run python modules/17-multi-lora-planner/lora_plan.py sweep --loras 22 --ranks 16 64 --target-modules q_proj,k_proj,v_proj,o_proj
llama-3.1-8b on 80 GiB x tp=1, util=0.9, context=4096, targets=q_proj,k_proj,v_proj,o_proj
max_loras  rank  slots GiB  KV tokens  seqs  KV lost
       22    16       0.56    450,427   109     1.0%
       22    64       2.23    436,699   106     4.0%
```

```console
$ uv run python modules/17-multi-lora-planner/lora_plan.py tp --model llama-3.1-70b --ranks 16
llama-3.1-70b, rank 16, all modules: LoRA slot memory per rank vs tp
 tp  MiB/slot/rank  x of 1/tp  fully-sharded MiB
  1          395.0       1.00              395.0
  2          267.5       1.35              197.5
  4          203.8       2.06               98.8
  8          171.9       3.48               49.4
```

```console
$ uv run python modules/17-multi-lora-planner/lora_plan.py sweep --model llama-3.1-70b --tp 4 --loras 8 22 --ranks 16 64
llama-3.1-70b on 80 GiB x tp=4, util=0.9, context=4096, targets=all
max_loras  rank  slots GiB  KV tokens  seqs  KV lost
        8    16       1.59    472,567   115     4.2%
        8    64       6.37    409,975   100    16.9%
       22    16       4.38    436,055   106    11.6%
       22    64      17.51    263,927    64    46.5%
```

```console
$ uv run python modules/17-multi-lora-planner/lora_plan.py sweep --model llama-3.1-70b --tp 4 --loras 8 22 --ranks 16 64 --fully-sharded
llama-3.1-70b on 80 GiB x tp=4, util=0.9, context=4096, targets=all
max_loras  rank  slots GiB  KV tokens  seqs  KV lost
        8    16       0.77    483,319   117     2.0%
        8    64       3.09    452,983   110     8.2%
       22    16       2.12    465,623   113     5.6%
       22    64       8.49    382,199    93    22.5%
```

```console
$ uv run python modules/17-multi-lora-planner/lora_sched_sim.py size
64 adapters (zipf s=1.1), max_seqs=64: distinct adapters running at once, analytic (M/G/inf) vs simulated
req/s   T s mean an mean sim p99 an p99 sim |   L TTFT p99  tok/s | L/2 TTFT p99  tok/s | uncapped p99
    1  4.60    3.84     3.70      8       8 |   8     0.30    204 |   4    17.42    204 |         0.30
  2.5  4.70    8.15     8.10     14      15 |  14     0.43    502 |   7    19.71    492 |         0.30
    5  5.34   14.66    14.48     22      22 |  22     0.31   1003 |  11    30.44   1001 |         0.30
```

```console
$ uv run python modules/17-multi-lora-planner/lora_sched_sim.py sweep --loras 8 11 16 22
3060 requests, 64 adapters (zipf s=1.1), 5.0 req/s, max_seqs=64, max_cpu_loras=all; TTFT in seconds; hot = top 4 adapters, tail = least popular half
policy loras    p50     p99     max hot p99 tail p50 tail p99  tok/s  slot  disk  stall
  vllm     8   8.60   84.22    93.2   73.75    47.29    90.04    972   376    64   2.8%
 aging     8  14.13   69.59    73.7   63.97    46.43    71.35    974   430    64   2.8%
  vllm    11   0.12   30.44    35.6   23.70    17.09    31.70   1001   637    64   3.1%
 aging    11   2.34   30.57    41.3   26.15    17.54    34.16    993   671    64   3.1%
  vllm    16   0.04    5.66     9.0    1.94     0.06     7.26   1003  1017    64   3.4%
 aging    16   0.04    6.18     8.5    3.41     0.06     6.81   1003  1017    64   3.4%
  vllm    22   0.04    0.31     1.1    0.30     0.04     0.54   1003   823    64   3.2%
 aging    22   0.04    0.31     1.1    0.30     0.04     0.54   1003   823    64   3.2%
```

```console
$ uv run python modules/17-multi-lora-planner/lora_sched_sim.py sweep --loras 11 16 22 --cpu-loras 1 --policies vllm
3060 requests, 64 adapters (zipf s=1.1), 5.0 req/s, max_seqs=64, max_cpu_loras=max(max_loras, 1); TTFT in seconds; hot = top 4 adapters, tail = least popular half
policy loras    p50     p99     max hot p99 tail p50 tail p99  tok/s  slot  disk  stall
  vllm    11   0.56   50.78    57.9   43.42    32.56    53.78    970   458   458  18.2%
  vllm    16   0.16   21.65    24.1   13.41    10.35    22.63    994   667   667  27.2%
  vllm    22   0.11    4.31     5.9    1.25     0.38     5.02   1001   786   786  32.3%
```

## Takeaways

- **Size `--max-loras` from traffic, not from memory.** On an 8B model, 22 r=16
  slots cost 1.72 GiB (3.1% of the KV cache). Giving them up to save memory is a
  bad trade. The sizing formula `p_k = 1 − exp(−λ·w_k·T)` agreed with the
  simulation to within 1.3% on the mean and exactly on the p99 at 5 req/s. It
  needs three numbers you already have: request rate, per-adapter traffic share,
  and mean request duration.
- **Too few slots shows up in TTFT, not throughput.** At half the required slots,
  tok/s fell by 0.2% while p99 TTFT went from 0.31 s to 30.4 s. A throughput
  dashboard stays green. Alert on per-adapter TTFT, or on queue time for requests
  skipped because of LoRA.
- **The tail adapters pay first.** At `max_loras=11`, the least popular half of the
  adapters (11.7% of traffic) had a p50 TTFT of 17 s while the median request
  overall waited 0.12 s. A shared multi-LoRA tier needs per-tenant SLOs, not just a
  fleet-wide p99.
- **Aging is not the fix.** It cut the worst-case wait when slots were very short
  (max 93 s → 74 s at 8 slots), but it raised p50 (8.6 s → 14.1 s). From 11 slots
  up the effect was mixed and within about 10% either way, because draining a slot leaves capacity idle.
  A fairness policy can't recover capacity you configured away.
- **Raise `--max-cpu-loras` above the default.** With the default
  (= `max_loras`), the GPU and CPU LRUs hold the same set, so every GPU miss is a
  disk load, and that load blocks the whole batch. A host-RAM cache for all 64 adapters is
  64 × 80 MiB = 5 GiB.
- **Standardize ranks or split pools.** A single r=128 adapter raises 22 slots from
  1.72 GiB to 13.75 GiB (KV loss 3.1% → 24.8%). Run high-rank adapters on their
  own replica, or retrain them at the fleet rank.
- **At TP>1, use `--fully-sharded-loras` and set `--lora-target-modules`.** For
  70B at TP=4, the per-rank slot is 2.06× the naive `1/tp` estimate. At 22 slots
  of r=64 that means 46.5% of KV lost, against 22.5% when fully sharded. If your
  adapters target attention only, restricting the targets cuts slot memory by
  about 3.1× on the 8B model (1.72 → 0.56 GiB at 22 slots of r=16).

## Limitations

- The memory model covers dense decoders (Llama/Mistral/Qwen2-style). It ignores
  MoE expert LoRA (`max_expert_lora_rank`), embedding and `lm_head` LoRA (off by
  default), Punica metadata buffers, and the extra CUDA-graph captures from
  `--specialize-active-lora`.
- The simulator treats prefill as a single step and ignores chunked prefill,
  preemption and prefix caching. Step-time constants and the disk-load latency
  are assumptions to replace with measurements. The extra LoRA compute per active
  adapter defaults to 0 (`step_per_adapter_s`).
- The M/G/∞ sizing assumes Poisson arrivals and no `max_seqs` saturation. Bursty
  tenants or a saturated batch need more headroom than it suggests.
- vLLM's scheduler changes often. The rules here match `c314ea5`. Re-check
  `waiting_lora_blocked` and `LoRAConfig` when you upgrade.

## Next

- Calibrate step time and adapter load latency with a real vLLM run (module 03
  load tester with a `--lora-modules` mix) and publish the measured numbers.
- A cost view: N dedicated merged-weight replicas vs one shared multi-LoRA pool,
  using measured per-active-adapter overhead.
- Adapter-affinity routing across replicas (consistent hashing on adapter) so each
  replica needs fewer slots.
