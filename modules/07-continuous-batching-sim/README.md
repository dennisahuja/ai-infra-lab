# 07 · Continuous batching simulator

**Question it answers:** *How do batch size and the scheduling policy trade
throughput for latency in an LLM server, and which knobs actually decide the
request rate one replica can serve within a TTFT/TPOT SLO?*

Batching decides most of an LLM server's cost. A decode step on an 8B model
reads all 16 GB of weights from HBM whether it produces 1 token or 64, so
batching more sequences makes their tokens almost free. But batching has
side effects: a request that joins a batch has to be *prefilled*, and a long
prefill stalls every sequence that is decoding. This module simulates one GPU
replica, step by step, under three schedulers and measures the resulting
TTFT, TPOT, stalls, throughput and SLO attainment.

Standard library only. Source: [`cbsim.py`](cbsim.py), tests:
[`test_cbsim.py`](test_cbsim.py).

## Approach

### Three schedulers
| policy | what happens each step | modelled on |
|---|---|---|
| `static` | Wait for `B` requests (or a 50 ms timeout), prefill them together, decode until the **longest** finishes. Finished slots stay empty. KV for prompt + output reserved up front. | request-level batching (pre-2022 serving) |
| `continuous` | Sequences join and leave every iteration. If a waiting prompt can be admitted (seat + KV + 8192-token budget), run a **prefill-only** step; otherwise a decode step. | Orca (OSDI '22), vLLM V0 default scheduler |
| `chunked` | Fixed **token budget** per step. All running decodes go first (1 token each), and the leftover budget is filled with prefill *chunks* (partial prompts first, then new admissions). | Sarathi-Serve (OSDI '24), vLLM V1 (chunked prefill on by default) |

### Paged KV cache and preemption
KV is allocated in 16-token blocks, with a 1% free-block watermark at admission
(as in vLLM). When decodes need a new block and none are free, the
latest-arrived running sequence is **preempted by recompute**: its blocks are
freed, it goes back to the front of the queue, and when readmitted it
re-prefills `prompt + tokens generated so far`, then continues.

### Step time: a roofline, not a guess
```
step = overhead + max( FLOPs / (peak · MFU),  (weights + KV read) / (HBM BW · MBU) )

FLOPs   = Σ 2·P·tokens  +  4·L·d·(new token × context token pairs)    (linear + attention)
KV read = Σ context tokens of every sequence in the step × kv_bytes_per_token
```
Defaults: **Llama-3.1-8B in BF16 on an H100 SXM**. P = 8.03 B, 32 layers,
d = 4096, 8 KV heads × 128 head_dim, so KV is
`2 · 32 · 8 · 128 · 2 B = 128 KiB/token`. Peak 989 TFLOPS dense BF16, 3.35 TB/s
HBM3, MFU 0.5, MBU 0.8, 1 ms per-step overhead. 40 GB of KV holds 305 k tokens.
The efficiency factors and overhead are assumptions. The architecture and
hardware numbers are the published specs.

One analytic result falls out of the model. Under chunked prefill with a
non-empty queue, `B` decodes use `B` tokens of the budget and the rest
prefills new prompts. Sequences arrive at `(budget − B)/p` per step and leave
at `B/(o − 1)`. Setting the two flows equal gives the steady-state batch:

```
B* = budget · (o − 1) / (p + o − 1)
```
The simulation matches it within 1% (102.3 measured vs 102.8 predicted,
tested in CI).

### Workload and metrics
Poisson arrivals with lognormal prompt (median 512, clipped 16–4096) and output
(median 128, clipped 1–1024) lengths, σ = 0.8, seeded. Mean prompt 706 and mean
output 186 tokens. Per request: TTFT, TPOT = (finish − first token)/(n − 1),
and the **worst inter-token gap** (stall). The SLO is TTFT ≤ 1 s **and**
TPOT ≤ 50 ms. *Max sustainable rate* = the highest rate at which ≥ 90% of
requests meet the SLO, at that rate and at every rate below it.

## Usage

```bash
python cbsim.py costs                # roofline table
python cbsim.py compare --rate 30    # three policies, one load level
python cbsim.py sweep                # SLO attainment vs rate, max sustainable rate
python cbsim.py batch                # offline: max_num_seqs vs throughput and TPOT
python cbsim.py chunk --rate 30      # chunk budget vs TTFT / TPOT / stalls
```
Library use:
```python
from cbsim import ChunkedPrefill, CostModel, SLO, make_workload, simulate

reqs = make_workload(n=1000, rate=30, seed=0)
res = simulate(
    reqs,
    ChunkedPrefill(max_num_seqs=256, token_budget=512),
    cost=CostModel(),
    kv_capacity_tokens=CostModel().kv_capacity_tokens(40),
)
print(res.summary(SLO(ttft_s=1.0, tpot_s=0.05)))
```

All output below is real, pasted from runs of the commands shown.

### The roofline
```
$ python cbsim.py costs
Llama-3.1-8B BF16 on H100 SXM: weights 16.1 GB, KV 128 KiB/token, 40 GB KV = 305,175 tokens
decode ridge point (weights only): batch ~185

decode step, every sequence at 1024 tokens of context
 batch  step ms    tok/s  bound by
     1     7.04      142    memory
     8     7.39     1082    memory
    32     8.60     3722    memory
    64    10.20     6274    memory
   128    13.41     9546    memory
   256    19.83    12912    memory
   512    32.66    15677    memory

prefill-only step, one prompt from an empty cache
tokens  step ms    tok/s
   128     7.00    18289
   512    17.77    28817
  2048    69.74    29367
  4096   142.92    28659
  8192   302.63    27069
```
Decode stays **memory-bound up to batch 512** in this model, even though the
weights-only ridge is ~185. Past ~128 sequences of 1k context, the KV read
outgrows the 16 GB weight read. A 4k prompt prefill costs ~143 ms, the
length of 20 decode steps, and in a prefill-only scheduler every running
user waits for it.

### Three policies at 30 req/s
```
$ python cbsim.py compare
1000 requests, Poisson 30 req/s, mean prompt 706, mean output 186 tokens; SLO TTFT<=1000ms TPOT<=50ms

policy          tok/s   TTFT50   TTFT99  TPOT50  TPOT99 ITLmax99  batch  SLO ok  TTFT✗  TPOT✗
                            ms       ms      ms      ms       ms
static            913    84653   165672     7.9     8.5        9    7.5    1.0%  99.0%   0.0%
continuous       4265      121     2025    47.3    71.1     1779  109.9   49.8%  16.1%  37.1%
chunked          4626      138      825    16.5    18.1       19   63.6  100.0%   0.0%   0.0%
```
`TTFT✗` and `TPOT✗` are the shares of requests that miss each half of the SLO.

### Rate sweep
```
$ python cbsim.py sweep
1000 requests per point; SLO attainment = share of requests with TTFT<=1000ms and TPOT<=50ms

 rate       static ok / TTFT99   continuous ok / TTFT99      chunked ok / TTFT99
    4          9.4% /    7.75s        100.0% /    0.13s        100.0% /    0.13s
    8          1.0% /   77.95s        100.0% /    0.15s        100.0% /    0.16s
   12          1.0% /  105.78s        100.0% /    0.19s        100.0% /    0.19s
   16          1.1% /  123.30s        100.0% /    0.22s        100.0% /    0.23s
   20          1.4% /  139.33s        100.0% /    0.25s        100.0% /    0.25s
   24          1.4% /  155.48s         99.3% /    0.29s        100.0% /    0.30s
   26          1.5% /  163.70s         91.2% /    0.31s        100.0% /    0.38s
   28          1.2% /  166.39s         78.6% /    0.81s        100.0% /    0.50s
   30          1.0% /  165.67s         49.8% /    2.03s        100.0% /    0.82s
   32          1.0% /  161.87s         36.9% /    3.63s         94.0% /    1.34s
   36          0.7% /  165.15s          5.6% /    6.56s         34.4% /    3.81s
   40          0.6% /  167.78s          7.2% /    9.00s         24.8% /    6.44s

max sustainable rate (>= 90% attainment at it and below):
  static      none
  continuous  26 req/s
  chunked     32 req/s
```

### Chunk budget
```
$ python cbsim.py chunk
1000 requests, Poisson 30 req/s

policy          tok/s   TTFT50   TTFT99  TPOT50  TPOT99 ITLmax99  batch  SLO ok  TTFT✗  TPOT✗
                            ms       ms      ms      ms       ms
no chunking      4265      121     2025    47.3    71.1     1779  109.9   49.8%  16.1%  37.1%
chunk 128        3091    11350    23699     8.2     8.6        9   24.9    4.0%  96.0%   0.0%
chunk 256        4715      306     1334     9.5     9.7       10   42.8   93.9%   6.1%   0.0%
chunk 512        4626      138      825    16.5    18.1       19   63.6  100.0%   0.0%   0.0%
chunk 1024       4534      109      520    23.9    35.1       38   81.5  100.0%   0.0%   0.0%
chunk 2048       4474       95      392    28.5    57.8       74   90.5   95.2%   0.0%   4.8%
chunk 4096       4461       94      411    29.4    67.1      143   92.7   92.2%   0.0%   7.8%
```

### Batch cap, offline (throughput mode)
```
$ python cbsim.py batch
offline: 1000 requests all queued at t=0, KV 40 GB

                     ------ continuous ------         ------ chunked 512 ------
max_num_seqs   tok/s  TPOT50  TPOT99  batch preempt    tok/s  TPOT50  TPOT99  batch
           1     140     7.0     7.1    1.0       0      140     7.0     7.1    1.0
           4     520     7.5     9.0    4.0       0      533     7.3     8.3    3.9
          16    1614     9.6    13.6   15.8       0     1784     8.7    11.1   15.6
          32    2414    12.4    18.3   29.5       0     2833    10.4    14.6   29.1
          64    3209    18.0    31.3   52.1       0     4011    13.8    17.9   50.5
         128    3876    29.2    59.5   85.7       0     4818    18.0    18.1   70.3
         256    4337    51.8   144.5  126.0       0     4818    18.0    18.1   70.3
         512    4512    67.6   257.7  146.6       1     4818    18.0    18.1   70.3
(TPOT in ms) chunked steady-state batch B* = 512*(o-1)/(p+o-1) = 102.8
```

## Takeaways
- **Static batching loses to the length distribution, not to the GPU.** A
  32-wide static batch averages **7.5** active sequences per decode step,
  because the batch runs until its longest output is done
  while finished slots sit empty. It tops out at ~900 tok/s, so even 4 req/s
  queues for seconds. Its TPOT looks great (8 ms) because the batch is nearly
  empty. With identical output lengths, static and continuous batching produce
  the same makespan (a test checks this), so all of the gain comes from
  output-length variance.
- **Continuous batching without chunking fails on TPOT, not throughput.** At
  30 req/s it still pushes 4.3k tok/s, but 37% of requests miss the 50 ms TPOT
  and the p99 worst stall is **1.8 s**: back-to-back prefill-only steps of up to
  8192 tokens freeze every running stream. Throughput dashboards would call
  this healthy. Users see the stream stop.
- **Chunked prefill buys ~23% more SLO-compliant capacity on the same GPU**
  (32 vs 26 req/s at ≥ 90% attainment), and the p99 worst stall drops from
  1.8 s to 19 ms. Mixing decodes into every step also spends the memory-bound
  decode "free compute" on prefill tokens.
- **The chunk budget is a U-curve.** At 30 req/s, a budget of 128 is too small:
  per-step overhead dominates, throughput falls to 3.1k tok/s and the queue
  builds (96% TTFT misses). Above 1024, prefill-heavy steps creep back into
  TPOT (p99 58–67 ms at 2048–4096). The sweet spot here is **512–1024**. It
  depends on prompt/output mix and hardware, so sweep it with your own traffic
  shape (module 03's load tester) instead of copying a default.
- **With chunked prefill, the token budget caps concurrency, not
  `max_num_seqs`.** Offline, raising `max_num_seqs` past 128 changes nothing
  (4818 tok/s, 18 ms TPOT): the steady-state batch is pinned at
  `B* = budget·(o−1)/(p+o−1) ≈ 103` for this workload. If you raise
  `--max-num-seqs` and nothing changes, raise `--max-num-batched-tokens`.
- **The batch-size knob is a straight throughput/latency trade.** For
  continuous batching offline, going from 32 to 256 sequences gives 1.8× the
  throughput (2414 → 4337 tok/s) but p99 TPOT goes from 18 ms to 145 ms. Pick
  `max_num_seqs` from the TPOT SLO, not from what fits in memory.

## Limitations
- The step time is a roofline with assumed MFU/MBU and a flat 1 ms overhead.
  It is not calibrated against vLLM or SGLang on real hardware. Absolute
  numbers (req/s, ms) are illustrative. The *orderings and shapes* (who wins,
  where the knee is, the B* law) are what transfer. To calibrate, fit
  `overhead`, `mfu` and `mbu` to a few measured step times.
- Attention kernels are modelled as FLOPs plus KV bytes. FlashAttention/paged
  kernel efficiency, CUDA graphs, tensor parallelism and communication are not
  modelled.
- No prefix caching, speculative decoding, priority scheduling or SLO-aware
  admission. Each would shift the curves. The `Policy` interface is small
  enough to add them.
- The KV pool is large (40 GB) relative to this workload, so preemption barely
  shows up in the headline runs. The KV-pressure behaviour (recompute
  preemption, watermark) is exercised by the tests with an 8k-token pool.
- Open-loop runs are 1000 requests long. Above saturation the queue is still
  growing when the run ends, so the TTFT columns at 36–40 req/s understate
  what a long run would show.

## Next
- Fit the cost model to measured vLLM step timings
  and report the calibration error.
- Add prefix caching (shared system prompts) and a disaggregated
  prefill/decode variant (separate prefill and decode pools).
