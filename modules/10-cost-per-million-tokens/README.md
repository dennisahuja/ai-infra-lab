# 10 · Cost per million tokens

**Question it answers:** *Self-hosted vs API: what does 1M tokens really cost at
a given utilization, and when does self-hosting actually win?*

The usual back-of-envelope is "an H100 costs $X/h and does Y tokens/s, so a
million tokens costs X / (3600·Y) · 1e6". Every term in that formula hides a
choice that can move the answer by 5–10×:

- **Y is not a constant.** It is the throughput at the largest batch that
  still meets your per-token latency SLO (TPOT), and it depends on the prompt
  to output ratio.
- **"Tokens" is ambiguous.** APIs charge input and output tokens at different
  prices. A GPU spends FLOPs on both.
- **You don't pay for the tokens you serve, you pay for the GPU-hours you
  provision.** Utilization comes from the traffic shape and the scaling
  policy. You don't get to pick it.

This module models all three and turns them into a break-even utilization
against an API price.

Standard library only. Source: [`tokencost.py`](tokencost.py).
Tests: [`test_tokencost.py`](test_tokencost.py).

## Approach

### 1. Operating point: a roofline step model with chunked prefill
In steady state with chunked prefill (vLLM's default scheduler), every engine
step decodes `B` sequences (one output token each) and prefills `B·r` prompt
tokens, where `r = p/o`. That keeps admissions in balance with completions.
Per step and per GPU, with tensor parallelism `tp`:

```
ctx      = p + o/2                                (mean cached tokens per decoding sequence)
FLOPs    = B·(2N + 4·L·h·ctx) + B·r·(2N + 4·L·h·p/2)            / tp
bytes    = W + B·ctx·kv_bytes_per_token                          / tp
t_step   = overhead + max(FLOPs / (peak·MFU), bytes / (BW·MBU)) / tp_eff
TPOT     = t_step
```

`N` is the parameter count, `W` the weight bytes, and `4·L·h` the attention FLOPs
per (query, cached-token) pair. KV bytes per token for Llama-3.1 is
`2·L·kv_heads·head_dim·2`: 128 KiB for the 8B model, 320 KiB for the 70B model
(both tested). The operating point is the largest `B` such that:

- `t_step(B) ≤ TPOT SLO` (`limit = slo`),
- `B·ctx·kv_bytes ≤ tp·(mem·gpu_mem_util − reserve) − W` (`limit = kv`),
- `B ≤ max_num_seqs` (`limit = batch-cap`).

`t_step` increases with `B`, so a binary search finds it. The GPU specs are
datasheet values: dense BF16 TFLOPS (half of NVIDIA's "with sparsity" figure)
and HBM bandwidth. The efficiency factors (MFU 0.5, MBU 0.8, 1 ms step
overhead, 0.85 TP efficiency) are **assumptions**, matching module 07. To
calibrate them, measure your stack with module 03.

### 2. Cost
```
replica $/h        = tp · gpu_$/h · (1 + overhead_frac)
$/M blended        = replica $/s / (u · (in_tok/s + out_tok/s)) · 1e6
API $/M blended    = (p·price_in + o·price_out) / (p + o)
break-even u*      = self-host $/M at u=1  /  API $/M blended
```
`u* > 100%` means the API is cheaper even when your GPUs are always busy.
`$/M output` charges all spend to output tokens. This is the number to compare
against people who quote output-token throughput only.

### 3. Utilization from traffic, not from a slider
`plan_fleet` takes 24 hourly request rates (a cosine between trough and peak),
the per-replica capacity in req/s at the SLO, a burst headroom, and a policy:
`static` provisions every hour for the peak, `autoscale` follows each hour's
rate down to a `min_replicas` floor. Utilization is served work divided by
provisioned capacity. Headroom caps it at `1/(1+headroom)`.

**Prices are inputs.** The defaults ($2.50/h H100, $3.50 H200, $1.50 A100-80,
$1.00 L40S, $0.60 L4, 15% non-GPU overhead, a hypothetical API at
$0.20/$0.60 per M for an 8B-class model and $0.60/$1.80 for a 70B-class model)
are round numbers I picked to illustrate the shape of the trade-off. They are
not quotes. Pass your own with `--gpu-hourly`, `--prices`, `--api-in` and
`--api-out`.

## Usage (real output)

```
$ python tokencost.py point --util 0.35
llama-3.1-8b on 1x h100-sxm, p=500 o=250
  batch 496 (slo-limited, compute-bound), step 49.9 ms
  throughput: 9,936 out tok/s + 19,873 in tok/s
  replica cost $2.88/h at utilization 35%
  self-host: $0.077/M blended, $0.230/M output,
             $0.057 per 1k requests
  API:       $0.333/M blended (in $0.2/M, out $0.6/M)
  break-even utilization: 8.0%
```

**Which GPU?** This uses the smallest TP that meets the SLO.
```
$ python tokencost.py gpus
llama-3.1-8b, p=500 o=250, TPOT <= 50 ms
gpu       tp $/GPU-h batch     limit out tok/s $/M blend break-even u
h100-sxm   1    2.50   496       slo     9,936     0.027         8.0%
h200       1    3.50   496       slo     9,936     0.038        11.3%
a100-80    1    1.50   156       slo     3,134     0.051        15.3%
l40s       1    1.00   181       slo     3,637     0.029         8.8%
l4         2    0.60    47       slo       944     0.135        40.6%

$ python tokencost.py gpus --model llama-3.1-70b --api-in 0.6 --api-out 1.8
llama-3.1-70b, p=500 o=250, TPOT <= 50 ms
gpu       tp $/GPU-h batch     limit out tok/s $/M blend break-even u
h100-sxm   4    2.50   193       slo     3,863     0.276        27.6%
h200       2    3.50    96       slo     1,931     0.386        38.6%
a100-80    4    1.50    60       slo     1,218     0.524        52.4%
l40s       8    1.00   141       slo     2,828     0.301        30.1%
l4         -  infeasible
```

**Does a tighter latency SLO cost more?** It depends on the regime.
```
$ python tokencost.py slo --prompt 200 --output 1500
llama-3.1-8b on 1x h100-sxm, p=200 o=1500
TPOT SLO batch     limit   bound out tok/s $/M blend
    15ms   172       slo  memory    11,479     0.061
    20ms   279       slo  memory    13,981     0.050
    30ms   433        kv  memory    15,972     0.044
    50ms   433        kv  memory    15,972     0.044
    80ms   433        kv  memory    15,972     0.044
   120ms   433        kv  memory    15,972     0.044

$ python tokencost.py slo --model llama-3.1-70b --tp 4
llama-3.1-70b on 4x h100-sxm, p=500 o=250
TPOT SLO batch     limit   bound out tok/s $/M blend
    15ms  infeasible
    20ms    74       slo compute     3,742     0.285
    30ms   114       slo compute     3,810     0.279
    50ms   193       slo compute     3,863     0.276
    80ms   311       slo compute     3,892     0.274
   120ms   469       slo compute     3,909     0.272
```

**Traffic mix.**
```
$ python tokencost.py mix
llama-3.1-8b on 1x h100-sxm, TPOT <= 50 ms
mix            p     o batch   bound $/M blend  $/M out  API $/M break-even u
chat         500   250   496 compute     0.027    0.080    0.333         8.0%
rag         4000   300    98 compute     0.028    0.406    0.228        12.4%
summarize   8000   400    50 compute     0.030    0.635    0.219        13.8%
generate     200  1500   433  memory     0.044    0.050    0.553         8.0%

$ python tokencost.py mix --model llama-3.1-70b --tp 4 --api-in 0.6 --api-out 1.8
llama-3.1-70b on 4x h100-sxm, TPOT <= 50 ms
mix            p     o batch   bound $/M blend  $/M out  API $/M break-even u
chat         500   250   193 compute     0.276    0.827    1.000        27.6%
rag         4000   300    39 compute     0.285    4.081    0.684        41.6%
summarize   8000   400    25 compute     0.295    6.201    0.657        44.9%
generate     200  1500   445 compute     0.279    0.316    1.659        16.8%
```

**What utilization do you actually get?**
```
$ python tokencost.py fleet --peak-rps 200
llama-3.1-8b on 1x h100-sxm: 39.75 req/s per replica at SLO
traffic: peak 200 req/s, trough 15% of peak, 7,452M tokens/day
policy     min peak rep rep-h/day   util $/M blend    $/day
static       1        7       168  41.3%     0.065      483
autoscale    2        7        97  71.6%     0.037      279
autoscale    1        7        94  73.9%     0.036      270
API                                          0.333    2,484
```

## Takeaways
- **Once a step is compute-bound, every token costs about 2N FLOPs, whether
  it is prompt or output.** Self-hosted $/M blended is almost flat across
  chat, RAG and summarization ($0.027–0.030 for the 8B model). API pricing is
  not flat: input is priced at a third of output, so the API's blended price
  falls as prompts get longer. Self-hosting has the biggest edge on
  generation-heavy traffic and the smallest on RAG and summarization (8B
  break-even 8% vs 12–14%, 70B 17% vs 42–45%). If your workload is mostly
  long prompts with short answers, an API is relatively cheaper than the
  headline output price suggests.
- **"$/M output tokens" can be off by more than 10×.** It is $0.08 for chat
  and $0.64 for summarization on the same GPU at the same SLO, because the
  summarization prompt FLOPs get charged to 400 output tokens. Always state
  the mix.
- **A tighter TPOT SLO only costs money in the memory-bound regime.** For
  decode-heavy traffic on the 8B model, going from 30 ms to 15 ms costs 39%
  more per token ($0.044 → $0.061). For a compute-bound mix the throughput
  curve is already flat: on 70B/4×H100, 20 ms vs 120 ms moves cost by only 5%.
  But below the batch-1 floor (`overhead + W/(tp·BW·MBU)/tp_eff` ≈ 16.5 ms
  here) no batch size works, and you need more TP, a faster GPU, or FP8.
- **Bandwidth only helps when you are memory-bound.** For a compute-bound mix,
  an H200 is the same 989 dense TFLOPS as an H100 at a higher price (tested).
  On 70B, H200×2 fits the weights on fewer GPUs but delivers half the FLOPs
  of H100×4, so it costs 40% more per token at these prices. Buy FLOPs per
  dollar for prefill-heavy traffic and bandwidth per dollar for
  decode-heavy traffic.
- **Utilization is the biggest lever, and you don't control it directly.**
  With a 15% overnight trough, provisioning for the peak gives 41%
  utilization. Hourly autoscaling gives 72–74% (capped at 83% by the 20%
  headroom), which cuts cost per token by 42–44%. The break-even utilization (8%
  for 8B chat at these prices) is the number to put in a design review. If
  realistic utilization isn't comfortably above it, use the API.

## Limitations
- The step model is analytic, not measured on a GPU. MFU, MBU, step overhead
  and TP efficiency are assumptions. Calibrate them with a load test (module
  03) before you trust absolute dollar figures. The relative conclusions (the
  regime, which lever matters) hold up better than the absolute numbers.
- TTFT is not modelled. Large compute-bound batches can meet TPOT while
  queueing prompts for a long time. Pair this with module 07's simulator for
  TTFT SLOs.
- KV capacity uses the steady-state mean context `p + o/2`, so worst-case
  fragmentation and preemption are ignored. `max_num_batched_tokens` is not
  enforced.
- GPU memory is counted as 1e9 bytes per datasheet GB, which is conservative.
  With these defaults, 70B in BF16 does not fit on 2×H100.
- Quantization (FP8/INT4 weights or KV), speculative decoding and prefix
  caching all change the math. Prefix caching in particular makes RAG prompts
  much cheaper. None of them are modelled yet.
- Hourly autoscaling assumes capacity is ready on the hour. Real GPU cold
  starts (image pull plus weight load) add lead time. See module 09's warm floor.
- The prices are illustrative inputs, not market data.
