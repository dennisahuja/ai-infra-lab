# 13 · DCGM GPU report

**Question it answers:** *We pay for 16 H100s. How many GPU-hours did we actually
use yesterday, which pods held GPUs and did nothing, and can we trust the
"utilisation" number on the dashboard?*

The usual answer comes from a Grafana panel of `DCGM_FI_DEV_GPU_UTIL`, and it is
wrong in three ways:
1. **GPU_UTIL is not utilisation.** It is the fraction of time *any* kernel was
   running. One kernel on 2 of 132 SMs reads as 100%. In the run below, GPU_UTIL
   says the fleet is 64% busy, while SM activity is 22% (on the GPUs that export it).
2. **An average hides the waste.** You have to attribute GPU-hours to pods:
   allocated and busy, allocated and idle, holding memory while idle, unallocated,
   unknown.
3. **The metric names just changed.** dcgm-exporter **4.9.0** (November 2026)
   renamed the default fields to their DCGM 4.7 names and changed their units:
   `DCGM_FI_DEV_GPU_UTIL` (%) became `DCGM_FI_DEV_GPU_UTIL_RATIO` (0–1),
   `DCGM_FI_DEV_FB_USED` (MiB) became `DCGM_FI_DEV_FB_USED_BYTES`, and the
   `Hostname` and `DCGM_FI_DRIVER_VERSION` labels became `hostname` and
   `DCGM_FI_SYSTEM_DRIVER_VERSION`. In a fleet partway through the upgrade, every
   query has to handle both schemas.

This module reads dcgm-exporter data (`/metrics` snapshots, a saved
`query_range` dump, or a live Prometheus), normalises both schemas, integrates
over time with explicit gap handling, and prints a per-pod waste report with
findings. It also ships Prometheus recording rules and alerts for the same logic,
checked with `promtool` in CI.

Standard library only. Source: [`dcgmreport.py`](dcgmreport.py). Tests:
[`test_dcgmreport.py`](test_dcgmreport.py). Rules:
[`examples/dcgm_rules.yml`](examples/dcgm_rules.yml).

## Approach

### Which "utilisation"?
| field (4.9+ name / pre-4.9 name) | what it measures | in default CSV |
|---|---|---|
| `DCGM_FI_DEV_GPU_UTIL_RATIO` / `DCGM_FI_DEV_GPU_UTIL` (%) | time at least one kernel was running (the nvidia-smi number) | yes |
| `DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO` / `..._GR_ENGINE_ACTIVE` | time the graphics/compute engine was active | yes |
| `DCGM_FI_PROF_SM_UTIL_RATIO` / `..._SM_ACTIVE` | cycles an SM had at least one warp, averaged over all SMs | **no (commented out)** |
| `DCGM_FI_PROF_TENSOR_UTIL_RATIO` / `..._PIPE_TENSOR_ACTIVE` | cycles the tensor (HMMA) pipe was active | yes |

"Busy" (for idle detection) is graphics-engine activity, falling back to
GPU_UTIL. That is the right question for "is anyone using this GPU". "Efficient"
needs SM activity, which the default `default-counters.csv` does not collect. The
report says so instead of guessing.

### Schema normalisation
Each field is known under both names. Legacy values are converted to 4.9+ units
(`/ 100` for percent, `* 1048576` for MiB). The code divides rather than
multiplying by 0.01, so 80% becomes exactly `0.8` in Python and in PromQL. When
both names report the same GPU, pod and timestamp, the 4.9+ value wins.

The PromQL version has a trap. `NEW or OLD / 100` keeps **two series** per GPU
across the upgrade, because `or` matches on the full label set and 4.9 renamed
two labels. `avg_over_time` and `sum` then count the GPU twice, or split it in
two. The recording rules aggregate first:
```
max by (UUID, GPU_I_ID, namespace, pod, container) (DCGM_FI_DEV_GPU_UTIL_RATIO)
  or max by (UUID, GPU_I_ID, namespace, pod, container) (DCGM_FI_DEV_GPU_UTIL) / 100
```
A promtool unit test plays an exporter upgrade (legacy series go stale at 30m,
4.9 series start) and asserts one continuous `gpu:gpu_util:ratio` series with
value 0.8 before and after. A mutation check with the naive `or` fails that test
with two series that carry different `Hostname`/`hostname` labels.

### Who owns a GPU?
dcgm-exporter adds `namespace`, `pod` and `container` labels for the pod holding
each GPU. Two traps:
- When Prometheus scrapes without `honor_labels`, the target's labels win and the
  workload's labels move to `exported_namespace` and `exported_pod`. The report
  prefers `exported_*` when present.
- On a GPU no pod holds, the only `pod` label may be the **exporter's own pod**
  (a target label). Counting that as an allocation makes every free GPU look
  taken. Pods matching `dcgm-exporter` are therefore treated as "unallocated".

With time-slicing, several pods report against one GPU UUID at the same
timestamp. Each gets `1/k` of the GPU-hour. GPU-wide fields that carry no pod
labels (power, for example) are merged into every pod's row.

### Time integration and gaps
Each sample holds until the next one: `GPU-h = Σ dt · share / 3600`. If the next
sample is more than `max_gap` away (default 300 s: an exporter restart, a failed
scrape, a node that went down), the sample covers one nominal step only. The rest
of the gap is handled by a **gap policy**:
- `unknown` (default): counted as no-data GPU-hours, attributed to nobody.
- `hold`: filled with the last value, which is what a long lookback does.
- `idle`: filled with zeros, which is what `or vector(0)` on a dashboard does.

### Findings
| finding | rule |
|---|---|
| `IDLE_ALLOCATED` | longest run of contiguous idle samples (busy < 5%) ≥ 1 h; cost = idle GPU-h × price |
| `MEMORY_HOARD` | idle **and** `fb_used / capacity ≥ 0.5` for ≥ 1 GPU-h (capacity = `FB_CAPACITY_BYTES`, or used + free + reserved) |
| `UTIL_INFLATED` | busy ≥ 50% but SM activity ≤ 25%, with SM coverage ≥ 50% of allocated time |
| `XID` | each *change* of `DCGM_FI_DEV_XID_ERROR` to a new non-zero code (it is a gauge of the last code, not a counter) |
| `DATA_GAP` | no-data time > 1% of a GPU's window |
| `UNALLOCATED` | GPU-hours with no pod; cost = hours × price |
| `NO_SM_METRIC`, `SCHEMA_MIX` | fleet-level notes on metric quality |

The `$/GPU-hour` price is an **input** (`--price`). The demo uses $2.50 as an
illustration, not a quote.

## Usage
```bash
uv run python modules/13-dcgm-gpu-report/dcgmreport.py --demo --price 2.5 --experiments
uv run python modules/13-dcgm-gpu-report/dcgmreport.py --prometheus http://prometheus:9090 --hours 24 --step 60 --price 2.5
uv run python modules/13-dcgm-gpu-report/dcgmreport.py --query-range dump.json --json
uv run python modules/13-dcgm-gpu-report/dcgmreport.py --exposition scrape-*.prom
uv run python modules/13-dcgm-gpu-report/dcgmreport.py --emit-rules > dcgm_rules.yml
```
`--prometheus` sends one `query_range` request that selects every understood
field under both names. It refuses windows above Prometheus' 11,000 points per
series locally, so it never fires a query the server will reject.

### Real output (synthetic fleet)
The demo is a **synthetic** day on 16 H100s (two nodes). Each workload was planted
to exercise one finding:
- a 4-GPU pretraining pod that stalls for 3 h with an XID
- three vLLM replicas on diurnal traffic that hold 90% of memory overnight
- a notebook used for 2 h
- a dev box holding 2 GPUs it never touches
- an embedding job with tiny batches
- two finetunes that run 06:00–20:00
- `node-a` on pre-4.9 metric names until 12:00
- `node-b` GPU 0 missing 40 minutes of scrapes

The numbers below measure the report against those planted facts. They are not
measurements of real GPUs.
```
GPU fleet report  2026-12-25 00:00 -> 2026-12-26 00:00 UTC (24.0 h)
16 GPUs | 384.0 GPU-h in window | 0.67 GPU-h no data (gap policy: unknown)
allocated 291.3 GPU-h (76%) | idle while allocated 88.1 GPU-h (30% of allocated) | unallocated 92.0 GPU-h

Utilisation over allocated GPU-h (time-weighted; [coverage]):
  GPU_UTIL (nvidia-smi)     64%  [100%]
  graphics engine active    63%  [100%]
  SM active                 22%  [42%]
  tensor pipe active        22%  [100%]

owner                            GPUs  alloc_h  idle_h  idle  busy    SM tensor    kWh   idle $
research/vscode-bob                 2     48.0    48.0  100%    0%    0%     0%    3.4     $120
research/jupyter-alice              1     24.0    22.0   92%    6%   n/a     2%    2.5      $55
train/llm-pretrain-7b-0             4     96.0    12.0   13%   85%   n/a    42%   57.2      $30
serving/vllm-llama-8b-2             1     23.3     2.1    9%   71%   26%    15%   11.9       $5
serving/vllm-llama-8b-1             1     24.0     2.0    8%   71%   n/a    16%   12.3       $5
serving/vllm-llama-8b-0             1     24.0     1.9    8%   72%   n/a    16%   12.3       $5
batch/embedder-0                    1     24.0     0.0    0%   95%    7%     3%   15.8       $0
train/finetune-lora-0               1     14.0     0.0    0%   96%   70%    40%    9.3       $0
train/finetune-lora-1               1     14.0     0.0    0%   96%   70%    40%    9.3       $0
<unallocated>                       5     92.0     0.0   n/a    0%    0%     0%    6.4     $230

Findings:
  [high] IDLE_ALLOCATED research/vscode-bob: 48.0 of 48.0 allocated GPU-h idle (busy < 5%); longest idle run 24.0 h on GPU-b0000006-0000-4000-8000-000000000000 [$120]
  [high] IDLE_ALLOCATED research/jupyter-alice: 22.0 of 24.0 allocated GPU-h idle (busy < 5%); longest idle run 12.0 h on GPU-a0000006-0000-4000-8000-000000000000 [$55]
  [high] XID GPU-a0000000-0000-4000-8000-000000000000: XID 13 at 2026-12-25 14:00 UTC while allocated to train/llm-pretrain-7b-0
  [medium] UNALLOCATED <unallocated>: 92.0 GPU-h with no pod attached (on 5 distinct GPUs): capacity nobody requested [$230]
  [medium] IDLE_ALLOCATED train/llm-pretrain-7b-0: 12.0 of 96.0 allocated GPU-h idle (busy < 5%); longest idle run 3.0 h on GPU-a0000000-0000-4000-8000-000000000000 [$30]
  [medium] IDLE_ALLOCATED serving/vllm-llama-8b-1: 2.0 of 24.0 allocated GPU-h idle (busy < 5%); longest idle run 1.5 h on GPU-a0000005-0000-4000-8000-000000000000 [$5]
  [medium] DATA_GAP GPU-b0000000-0000-4000-8000-000000000000: no samples for 0.67 h of 24.0 h (exporter restart or scrape failure); counted as unknown, not as idle
  [medium] UTIL_INFLATED batch/embedder-0: GPU looks 95% busy but SMs are 7% active: a kernel is always running, on few SMs (small batches, launch-bound). Busy is not efficient
  [medium] MEMORY_HOARD serving/vllm-llama-8b-0: held >= 50% of GPU memory while idle for 1.9 GPU-h: memory allocated, compute not (a stalled job, or a server with no traffic: vLLM preallocates its KV cache, so memory never drops)
  [medium] MEMORY_HOARD serving/vllm-llama-8b-1: held >= 50% of GPU memory while idle for 2.0 GPU-h: memory allocated, compute not (a stalled job, or a server with no traffic: vLLM preallocates its KV cache, so memory never drops)
  [medium] MEMORY_HOARD serving/vllm-llama-8b-2: held >= 50% of GPU memory while idle for 2.1 GPU-h: memory allocated, compute not (a stalled job, or a server with no traffic: vLLM preallocates its KV cache, so memory never drops)
  [medium] MEMORY_HOARD train/llm-pretrain-7b-0: held >= 50% of GPU memory while idle for 12.0 GPU-h: memory allocated, compute not (a stalled job, or a server with no traffic: vLLM preallocates its KV cache, so memory never drops)
  [info] NO_SM_METRIC fleet: 8/16 GPUs export no SM-activity field, so busy is graphics-engine time only; enable DCGM_FI_PROF_SM_UTIL_RATIO (commented out in default-counters.csv) to see how much of each SM is used
  [info] SCHEMA_MIX fleet: 0 GPUs on pre-4.9 names, 8 on 4.9+ names, 8 switched in the window; units normalised (% -> ratio, MiB -> bytes). Dashboards on one schema go blank on the other
```

### Experiments
```
Gap policy (node-b GPU 0, a vLLM replica, loses 40 min of scrapes at 14:00, near peak):
  policy     no-data GPU-h  vllm-2 alloc h  idle h  busy h
  unknown             0.67           23.33    2.13   16.52
  hold                0.00           24.00    2.13   17.19
  idle                0.00           24.00    2.80   16.52
```
The 40-minute gap falls near peak traffic. `hold` invents 0.67 busy GPU-hours.
`idle` invents 0.67 *idle* GPU-hours, which flags a replica as wasted during
its busiest hour. `unknown` reports the hole as a hole.

```
Idle threshold sweep (busy = graphics engine active):
  threshold   idle GPU-h  idle %   idle $
  0.01              84.3     29%     $211
  0.02              85.4     29%     $214
  0.05              88.1     30%     $220
  0.10              90.9     31%     $227
  0.20              94.8     33%     $237
```
Moving the threshold from 1% to 20% only shifts idle time by about 10 GPU-h,
because real idleness (dev boxes, stalls, nights) sits near zero, not near the
threshold. Check this on your own fleet before you argue about the threshold.

```
Schema mix: reading legacy values as 4.9+ units vs normalising:
                         GPU_UTIL mean  hoard GPU-h
  legacy read as new             21.48         18.1
  normalised                      0.64         18.1
  (hoarding is a used/capacity ratio, so it survives the unit change; anything absolute does not)
```
A pipeline that reads legacy percent as a 4.9 ratio reports the fleet as
**2,148% utilised**. A dashboard still querying `DCGM_FI_DEV_GPU_UTIL` after the
upgrade does something worse: it goes **blank**, and an alert on
`DCGM_FI_DEV_GPU_UTIL < 5` stops firing without telling anyone. The
`DCGMMetricsMissing` alert (`absent(new) and absent(old)`) catches that.

### Prometheus rules
`examples/dcgm_rules.yml` (generated by `--emit-rules`, checked by `promtool
check rules` and by promtool unit tests in CI):
- `gpu:{gpu_util,gr_active,sm_active,tensor_active}:ratio`, `gpu:fb_used:bytes`,
  `gpu:fb_capacity:bytes`, `gpu:power:watts`: schema-agnostic, one series per GPU
  and pod
- `gpu:busy:ratio`, `namespace:gpu_allocated:count`, `namespace:gpu_idle:count`
- `GPUAllocatedButIdle`: `max_over_time(gpu:busy:ratio{pod!=""}[30m]) < 0.05`
  for 90m. The promtool tests pin the timing. A pod idle from start fires at 90m
  (not 85m). A pod busy until 60m fires at 180m (not 175m), because Prometheus 3
  range selectors are left-open, so the last busy sample leaves the window at
  60m + 30m. A busy pod never fires.
- `DCGMMetricsMissing`: no utilisation series under either schema for 10m.

## Takeaways
- **Measure waste in GPU-hours per pod, not as a fleet-average percentage.** "30%
  of allocated GPU-hours idle" plus a ranked list of owners is actionable. "64%
  average utilisation" is not. Here, a dev box nobody uses (48 GPU-h) and a
  notebook (22 GPU-h) waste more than the 3-hour training stall across 4 GPUs
  (12 GPU-h).
- **GPU_UTIL measures occupancy in time, not in space.** The embedder reads 95%
  busy while its SMs are 7% active. Graphics-engine activity has the same blind
  spot. Turn on `DCGM_FI_PROF_SM_UTIL_RATIO` (it is off by default) before you
  claim efficiency.
- **Memory is not a load signal for LLM serving.** vLLM preallocates its KV cache
  (`--gpu-memory-utilization`, 0.9 by default), so `fb_used` stays at 90% at 3 a.m.
  Idle plus high memory means a replica to scale to zero, or a stalled job to kill.
- **A missing sample is unknown, not zero and not "same as before".** Both common
  defaults bias the report in a predictable direction.
- **Metric renames are an SLO risk.** After a dcgm-exporter upgrade, dashboards go
  silent instead of failing loudly. Aggregate away renamed labels before `or`,
  and alert on `absent()` under both schemas.

## Limitations
- The demo is synthetic. All workloads, power draws and the price are illustrative
  inputs, chosen to exercise each finding, not measured hardware behaviour.
- **MIG:** instances are keyed as `UUID/migN`, and since 4.9 the exporter reports
  GPU-wide fields once per physical GPU. The report does not yet weight MIG slices
  by size (a 1g.10gb slice counts as one "GPU"), so MIG fleets need a
  slice-weighted share.
- **Time-slicing:** allocation is split equally between pods. A pod's per-process
  utilisation can sum above 1.0 (4.9 release notes). The report clamps busy at 1
  but does not model contention.
- `XID_ERROR` is a last-value gauge, so a repeat of the same code is invisible.
  Prefer the exporter's `DCGM_EXP_XID_ERRORS_TOTAL` counter where enabled.
- Busy below 5% for a full hour is the idle heuristic. A job that wakes every 10
  minutes for one sample breaks idle runs, which under-reports waste.
- Live Prometheus mode reads one window per call. For long periods, run it
  daily and add up the JSON output, or point it at recording rules.

## Next
- Slice-weighted MIG shares (`GPU_I_PROFILE` → fraction of the GPU)
- Energy from `DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL` with counter-reset handling
  (power × dt today)
- A Grafana dashboard JSON built on the recording rules
