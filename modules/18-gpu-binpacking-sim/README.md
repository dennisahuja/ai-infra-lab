# 18 · gpu-binpacking-sim

**Production question:** we run a mixed inference fleet (embedders, rerankers, ASR,
8B and 70B LLMs) on A100/H100s. Should each pod get a whole GPU, a MIG slice, or a
time-sliced share? How many GPUs does each choice really need, and what breaks?

`gpupack.py` answers that with three models, each built at the level the real
system enforces it:

| Mode | What enforces it | Model here |
|---|---|---|
| Whole GPU | kubelet device plugin, `nvidia.com/gpu: 1` | 1 pod per GPU |
| MIG (mixed strategy) | driver placement rules; pods request `nvidia.com/mig-<profile>` | exact placement on the 8-slice memory grid; exact fleet optimum; FFD; 1- and 2-layout node pools; online churn |
| Time-slicing | device plugin `sharing.timeSlicing.replicas`; scheduler sees only a count | Monte Carlo over memory-blind co-locations; memory-aware packer as best case |

## Approach

### MIG placement is a 1-D interval problem, not slice counting

A GPU in MIG mode has 8 memory slices and 7 compute slices. Each GPU-instance
profile occupies a contiguous run of memory slices, and may only *start* at the
offsets the driver publishes (`nvidia-smi mig -lgipp`):

| A100/H100 profile (80 GB names) | compute | memory slices | legal starts |
|---|---|---|---|
| 1g.10gb | 1 | 1 | 0–6 (never 7) |
| 1g.20gb | 1 | 2 | 0, 2, 4, 6 |
| 2g.20gb | 2 | 2 | 0, 2, 4 |
| 3g.40gb | 3 | 4 | 0, 4 |
| 4g.40gb | 4 | 4 | 0 |
| 7g.80gb | 7 | 8 | 0 |

`place()` backtracks over those offsets with a bitmask (widest first, ≤7
instances, so it is instant). `layouts()` enumerates every placeable multiset:
**77 layouts, 28 maximal** on A100/H100 (the same grid is used for A100-40GB and
H200-141GB, with their own profile names).

Two results from exhaustive checks (both are in the tests):

1. **"A GPU is 7 slices" is wrong.** `3g + 3g + 1g` is 7/7 compute slices but
   needs 9/8 memory slices.
2. **Counting *both* axes (Σg ≤ 7 and Σwidth ≤ 8) gives the same answer as
   real placement on an empty GPU.** I checked every multiset up to 8 instances
   on all four GPUs. The offsets still matter once a GPU is live. With a 1g at
   slot 1 and another at slot 5, the counts say a 3g fits (g = 5, width = 6),
   but both 3g starts (0 and 4) are blocked.

### Sizing a pod to a profile

The smallest profile with `mem_gb × usable ≥ need` and `g/7 ≥ sm`, where `sm` is
the share of a full GPU's compute the pod needs to hold its latency SLO. `usable
= 0.95` by default. On A100-SXM4-40GB, `nvidia-smi mig -lgip` reports 4.75 /
9.75 / 19.62 / 39.50 GiB for the 5 / 10 / 20 / 40 GB profiles (ratios
0.95–0.99), so a profile's name overstates what it holds. The same output shows
7g.40gb with 98 SMs, against 108 on the full A100: turning MIG on costs about 9%
of SMs even before you split the GPU.

### Fleet packing

With the mixed strategy a 1g pod requests `nvidia.com/mig-1g.10gb`. It never
silently lands in a spare 2g, so demand is a vector of exact profile counts
*d*.

- **Exact optimum:** `f(d) = 1 + min_L f(max(d − L, 0))` over the 28 maximal
  layouts *L*, memoised. Symmetry break: some GPU must host the largest
  outstanding profile, so only layouts containing it are branched on. Matches
  brute force on 40 random instances in the tests.
- **First-fit decreasing** with real offsets (what a simple operator does).
- **Node pools:** in practice a layout is a `nvidia.com/mig.config` label on a
  node pool. The best single layout, or pair of layouts, is found by search. Pods
  needing 7g go to a MIG-disabled pool.
- **Lower bound:** `max(⌈Σg/7⌉, ⌈Σwidth/8⌉, #4g + #7g)` (both only start at 0).
- `--emit-mig-parted` writes a **mig-parted config** for the optimal plan, with one
  named config per distinct 8-GPU node layout. The tests round-trip it through
  YAML, re-check every GPU's placement, and check that the totals equal demand.

### Time-slicing

The device plugin advertises `replicas` copies of `nvidia.com/gpu` per GPU.
There is no memory or fault isolation, and the scheduler cannot see memory.
So the honest model is a *distribution* over co-locations: each trial assigns
pods to slots uniformly at random on ⌈n/R⌉ GPUs. It records OOM (Σmem > usable
HBM) and overcommit (Σsm > 1). The latency stretch is idealised as Σsm with zero
context-switch cost, so overcommit harm is a lower bound. `worst_case_oom`
checks whether a legal placement of the R largest pods together OOMs. A vector
first-fit-decreasing packer on (mem, sm) gives the best case for sharing
without isolation, i.e. a memory-aware scheduler.

### Online MIG churn

`online_sim` runs dynamic MIG: create an instance per pod and destroy it on
exit, with no live repacking. It uses Poisson arrivals, exp(1) lifetimes, a
fixed fleet, and a profile mix. Four allocators cross two choices: **which GPU**
(first vs fullest) and **which offset** (lowest vs keep the most wide
placements open). Choosing the offset needs an API that accepts one (NVML
`nvmlDeviceCreateGpuInstanceWithPlacement`). A rejection is counted as
*fragmentation* when some GPU's slice counts would have admitted it. By result
2, that is exactly the set of requests that repacking one GPU would have
admitted.

## Usage (real output)

```
$ uv run python modules/18-gpu-binpacking-sim/gpupack.py --emit-mig-parted plan.yaml
gpu=a100-80gb usable=0.95 pods=34 resident_mem=590GB
MIG profile per pod class (smallest with mem*usable >= need and g/7 >= sm):
  embedder             7GB sm=0.10 x14  -> 1g.10gb
  reranker            14GB sm=0.12 x6   -> 1g.20gb
  asr                  9GB sm=0.25 x4   -> 2g.20gb
  llm-8b              30GB sm=0.40 x6   -> 3g.40gb
  llm-8b-longctx      36GB sm=0.50 x2   -> 4g.40gb
  llm-70b-awq         60GB sm=0.90 x2   -> 7g.80gb

strategy                                  GPUs  mem util  isolation
whole GPU (1 pod / GPU)                     34     21.7%  full
MIG, "7 slices per GPU" (not placeable)     10     73.8%  -
MIG, first-fit decreasing w/ placement      11     67.0%  HW (SM, L2, HBM)
MIG, exact optimum per-GPU layouts          11     67.0%  HW (SM, L2, HBM)
MIG, 1 layout + whole-GPU pool for 7g      inf        -   HW (SM, L2, HBM)
MIG, 2 layouts + whole-GPU pool for 7g      12     61.5%  HW (SM, L2, HBM)
time-slicing, memory-aware packer            9     81.9%  none
  one layout: infeasible (no layout holds every profile class)
  two pools: 3 x [1g.20gb + 1g.20gb + 4g.40gb]
  two pools: 7 x [1g.10gb + 1g.10gb + 2g.20gb + 3g.40gb]
  two pools: 2 x [MIG disabled (whole GPU)]
lower bounds: MIG slices 11, any sharing scheme 9

time-slicing, scheduler-blind (2000 random placements; stretch = sum(sm), no switch cost):
replicas  GPUs  P(any OOM)  OOM GPUs  P(overcommit)  pods slowed  worst-case OOM
       2    17       0.469      0.53          0.827          2.3            True
       3    12       0.947      1.61          1.000          7.0            True
       4     9       1.000      3.02          1.000         13.1            True
       6     6       1.000      4.22          1.000         26.6            True

wrote plan.yaml

$ head -12 plan.yaml
# nodes per config: plan-0=1, plan-1=1
version: v1
mig-configs:
  plan-0:
    - devices: [0, 1]
      mig-enabled: true
      mig-devices:
        "1g.10gb": 6
        "1g.20gb": 1
    - devices: [2]
      mig-enabled: true
      mig-devices:

$ uv run python modules/18-gpu-binpacking-sim/gpupack.py --check 3g.40gb,3g.40gb,1g.10gb
slice counting says: does not fit
placement: NONE (no legal start offsets)
$ uv run python modules/18-gpu-binpacking-sim/gpupack.py --check 3g.40gb,2g.20gb,1g.10gb,1g.10gb
slice counting says: fits
placement: 2g.20gb@0, 1g.10gb@2, 1g.10gb@3, 3g.40gb@4

$ uv run python modules/18-gpu-binpacking-sim/gpupack.py --online
gpu=a100-80gb fleet=16 mix={'1g.10gb': 4, '1g.20gb': 1, '2g.20gb': 2, '3g.40gb': 2, '4g.40gb': 1} arrivals=20000 seeds=0..4
 load policy            reject (mean +- sd)  frag-reject  frag share  busy g/GPU
 0.60 first-fit              0.51% +- 0.09%        0.32%       62.6%        4.12
 0.60 first-fit-offset       0.41% +- 0.11%        0.21%       50.6%        4.18
 0.60 pack                   0.34% +- 0.09%        0.25%       73.2%        4.14
 0.60 best-fit               0.29% +- 0.04%        0.19%       66.0%        4.14
 0.75 first-fit              2.96% +- 0.46%        1.48%       50.1%        4.92
 0.75 first-fit-offset       2.85% +- 0.16%        1.24%       43.7%        4.96
 0.75 pack                   2.99% +- 0.19%        2.00%       66.9%        4.98
 0.75 best-fit               2.92% +- 0.15%        1.86%       63.6%        5.00
 0.90 first-fit              8.03% +- 0.26%        3.66%       45.6%        5.41
 0.90 first-fit-offset       7.40% +- 0.35%        3.02%       40.8%        5.42
 0.90 pack                   7.74% +- 0.56%        4.62%       59.7%        5.42
 0.90 best-fit               7.40% +- 0.24%        4.37%       59.1%        5.45
```

Other entry points: `--layouts` (list the maximal layouts), `--workload fleet.json`
(`[{"name","mem_gb","sm","count"}]`), `--gpu a100-40gb|a100-80gb|h100-80gb|h200-141gb`,
`--emit-timeslicing R` (device-plugin `sharing.timeSlicing` config).

The demo fleet's memory and SM figures are illustrative assumptions, not
measurements. Every GPU count above is computed from them.

## Takeaways

- **MIG cut this fleet from 34 GPUs to 11 (3.1×)** with hardware isolation. The
  exact optimum equals the slice lower bound, so no cleverer packer can beat it.
  Whole-GPU placement used 21.7% of resident memory. MIG used 67.0%.
- **The "7 slices per GPU" planner under-buys by 10% (10 vs 11 GPUs).** The
  memory axis binds first: 3g + 3g already uses all 8 memory slices, so the two
  1g pods a compute count would pair with them need another GPU.
- **Layout count is an operational cost.** No single layout can host 1g, 1g-wide,
  2g, 3g *and* 4g pods together. One `mig.config` for every node is infeasible
  for this fleet, and two pools cost 12 GPUs (+9.1% over the per-GPU optimum of 11).
  Per-device layouts in one mig-parted config get back the last GPU.
- **Time-slicing looks cheaper and isn't safe.** A memory-aware packer needs 9
  GPUs (18% fewer than MIG), but the stock scheduler is memory-blind. At
  `replicas: 4`, all 2000 random placements OOMed at least one GPU (3.02 GPUs on
  average). Even `replicas: 2` OOMed in 46.9% of placements, and in *every*
  configuration some legal placement OOMs. Time-slicing is only safe when every
  pod on the pool has the same size and `R × mem ≤ HBM`. The tests check this
  closed form.
- **In dynamic MIG, most rejections are fragmentation, not capacity.** 41–73% of
  rejected requests would have fit after repacking a single GPU. Choosing the
  offset helps at moderate headroom: best-fit cuts rejections 43% at load 0.6
  (0.51% → 0.29%) and 7.8% at 0.9 (8.03% → 7.40%). At 0.75 every policy is
  within noise (about 2.9%). The big lever is a drain-and-repack loop. A smarter
  allocator alone gets you little.

## Limitations

- Placement grids are the A100/H100 ones from `nvidia-smi mig -lgipp`, also
  applied to H200. Blackwell grids, `+me` media profiles and compute-instance
  sub-splits (CIs inside a GI) are not modelled.
- `sm` is a single scalar. Real interference depends on memory bandwidth, L2
  and batch shape. MIG partitions L2 and bandwidth and time-slicing does not, so
  the time-slicing numbers are optimistic.
- Time-slicing context-switch overhead is taken as zero. MPS (the device
  plugin's `sharing.mps`) is not modelled.
- Online sim: exponential lifetimes, no reconfiguration latency, and no
  node-level reboot or drain cost for changing `mig.config`.
- The two-pool search covers layout pairs over maximal layouts and is exact for
  that family, not for three or more pools.

## Next

- Online repack policy: periodically drain the worst-fragmented GPU and
  recreate its instances at canonical offsets. Measure recovered admissions
  against evicted pods.
- MPS as a fourth mode (per-client memory limit and active-thread percentage).
- Feed measured `sm` and memory from module 13's DCGM report instead of
  assumptions.
