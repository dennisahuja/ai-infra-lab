# 03 · Inference load tester (TTFT, TPOT, goodput)

**Question it answers:** *What are TTFT, TPOT and p99 latency under load for an
OpenAI-compatible endpoint, and how much traffic can it take before it misses
its SLO?*

For an LLM endpoint, "p99 latency" on its own tells you very little. A 4-second
response can be fine (a long answer at a steady 20 ms/token) or terrible (3.5 s
in a queue before the first token). Users feel two separate things, and a
serving engine trades one off against the other:

| Metric | Definition | Dominated by |
|---|---|---|
| **TTFT**, time to first token | first content chunk − request start | queueing + prefill |
| **TPOT**, time per output token | `(e2e − TTFT) / (output_tokens − 1)` | decode step time, which grows with batch size |
| **ITL**, inter-token latency | gap between consecutive content chunks | same as TPOT, but also shows stalls and jitter |
| **Goodput** | requests/s that met *every* SLO (TTFT ≤ x **and** TPOT ≤ y) | all of the above |

`loadtest.py` measures these against any `/v1/chat/completions` or
`/v1/completions` endpoint (vLLM, TGI, SGLang, Ollama, OpenAI). `mockllm.py` is
a stand-in server that behaves like a continuous-batching engine, so the module
can be run and tested without a GPU.

## Approach

### Measuring the stream correctly
- **Standard library only.** It uses raw asyncio sockets, its own HTTP/1.1
  chunked-transfer decoder and an incremental SSE parser. Client libraries can
  buffer the stream and blur TTFT/ITL. Here every timestamp is taken as soon as
  the bytes arrive.
- **The role-only first chunk is not a token.** OpenAI and vLLM start a chat
  stream with `{"delta": {"role": "assistant", "content": ""}}`. If you time that
  chunk as the first token, your TTFT comes out too good. TTFT starts at the
  first chunk with non-empty content.
- **Token counts come from the server when it reports them.** Requests set
  `stream_options.include_usage`, and `usage.completion_tokens` from the final
  chunk is what TPOT uses. Counting chunks is only the fallback, because servers
  can pack several tokens into one chunk.
- **Errors are data, not exceptions.** 4xx/5xx responses, refused connections,
  timeouts and streams that end with no content all become failed results. They
  count against SLO attainment, so an endpoint can't look better by failing
  fast.

### Closed loop vs open loop (and coordinated omission)
- **Closed loop** (`--concurrency N`): N users, each sends its next request the
  moment the previous one finishes. When the server slows down, the offered load
  drops with it. That makes closed loop good for finding the throughput ceiling
  and misleading about latency.
- **Open loop** (`--rate R`): arrivals follow a Poisson process (exponential
  gaps, mean `1/R`), the way independent users actually behave. Latency is
  measured from the **scheduled** arrival time, not the moment the client got
  around to sending. If the client is backed up (for example by
  `--max-inflight`), that wait still counts. Leaving it out is the classic
  *coordinated omission* bug, which hides exactly the tail you're trying to
  measure. There's a test that checks this.

### The mock engine
`mockllm.py` runs a step loop like vLLM's scheduler:

```
running ≤ max_num_seqs            (the rest wait in FIFO → TTFT grows)
step_ms = step_base + step_per_seq · batch + prefill_ms_per_1k · admitted_prompt_tokens / 1000
each step emits one token to every running sequence
```

So batching raises total tokens/s (step cost is mostly fixed) but slows every
individual stream (TPOT rises with batch size). Above `max_num_seqs`, requests
wait for a slot. That is the shape of a real engine's latency/throughput curve.
The mock's absolute numbers are not GPU numbers.

## Usage

```bash
# against a real server
python loadtest.py --url http://localhost:8000/v1/chat/completions \
    --model meta-llama/Llama-3.1-8B-Instruct --concurrency 16 --requests 200 \
    --prompt-tokens 512 --max-tokens 256 --slo-ttft 0.5 --slo-tpot 0.05
python loadtest.py --url ... --rate 8 --requests 500        # open loop
python loadtest.py --url ... --sweep 1,4,16,64 --json        # machine-readable

# self-contained: start the mock in-process
python loadtest.py --mock --concurrency 8 --requests 40 --slo-ttft 0.5 --slo-tpot 0.05
```

The API key is read from `$OPENAI_API_KEY` (set `--api-key-env` to use another
variable). It is never passed on the command line.

### Real output: one run
Against the mock (`max_num_seqs=16`, 8 ms base step + 0.5 ms/seq, 20 ms prefill
per 1k prompt tokens), 256-word prompts, 128 output tokens, measured on an Apple
Silicon laptop:

```
requests 40  ok 40  errors 0  duration 9.09s
throughput 4.40 req/s  563 output tok/s
(ms)       mean      p50      p90      p99
ttft       52.4     45.8     67.5     68.8
tpot       13.9     13.9     14.0     14.0
itl        13.9     14.0     14.3     15.3
e2e      1816.3   1812.0   1826.7   1826.7
SLO attainment 100.0%  goodput 4.40 req/s
```

### Real output: closed-loop sweep
`--sweep 1,4,8,16,24,32,64 --requests 96 --max-tokens 64 --slo-ttft 0.5 --slo-tpot 0.02`

```
  load   req/s   tok/s  ttft p50  ttft p99  tpot p50  tpot p99   slo%  goodput
     1    1.51      97      17.3      18.1      10.2      10.4   100%     1.51
     4    5.09     326      34.7      44.4      11.9      12.1   100%     5.09
     8    8.55     548      55.7      69.0      13.9      14.1   100%     8.55
    16   12.89     825     104.4     121.5      18.0      18.2   100%    12.89
    24   13.02     833     115.5    1285.2      18.5      18.6    58%     7.59
    32   13.02     833    1319.8    1342.6      17.9      18.1    17%     2.17
    64   13.03     834    3159.8    3781.1      17.9      18.0    17%     2.17
```

### Real output: open-loop sweep
`--sweep-mode rate --sweep 4,8,12,14,16 --requests 150 --max-tokens 64` (same SLO)

```
  load   req/s   tok/s  ttft p50  ttft p99  tpot p50  tpot p99   slo%  goodput
     4    3.54     227      26.4      34.2      11.7      13.8   100%     3.54
     8    6.95     445      29.5      42.9      13.8      16.5   100%     6.95
    12   10.12     648      35.3     268.2      16.9      18.7   100%    10.12
    14   11.28     722      41.6     593.5      18.2      19.0    95%    10.68
    16   12.20     781     264.5    1150.3      18.8      19.0    76%     9.28
```

(In open loop, `req/s` is completions divided by the time from the first
arrival to the last completion. It sits a little below the offered rate because
of Poisson variance and the drain at the end.)

## Takeaways

- **Batching buys throughput with per-token latency.** From 1 to 16 users,
  output tok/s went up 8.5× (97 → 825) while TPOT went up only 1.76× (10.2 →
  18.0 ms). That trade is why continuous batching exists, and why a TPOT SLO,
  not GPU utilisation, should decide `max_num_seqs`.
- **Past the batch limit, all extra load turns into TTFT.** From 16 to 64 users,
  throughput was flat at ~833 tok/s and TPOT didn't move. TTFT p50 went from 104
  ms to 3.2 s, all of it time in the queue. A dashboard that only shows tok/s
  and TPOT would look healthy while users waited seconds for a first token.
  **Alert on TTFT and queue depth** (`vllm:num_requests_waiting`), not only
  throughput.
- **Goodput collapses before throughput does.** At 24 users, raw throughput is
  at its peak (13.0 req/s), but goodput has fallen to 7.6 req/s because 42% of
  requests miss the TTFT SLO. Plan capacity from the knee of the goodput curve
  (here ~16 users or ~12–14 req/s), not from peak throughput.
- **Open loop shows the tail sooner.** At 12 req/s, about 92% of the measured
  capacity, the medians look fine (TTFT p50 35 ms) but p99 is already 268 ms. At
  16 req/s, which is above capacity, the queue grows without bound, so p99
  depends on how long the test runs. Closed-loop tests can't show this, because
  they slow their own arrivals down.
- **Little's law is a free sanity check.** In a closed loop, `L = λ·W`. At 64
  users and 13.03 req/s, mean time in the system should be 64 / 13.03 ≈ 4.9 s,
  which fits a ~3.2 s TTFT plus 63 tokens × 18 ms. If your load tester's numbers
  break Little's law, the measurement is wrong.
- **Prefill hurts in waves.** At 16 users, TTFT p50 is 104 ms, even though no
  request ever waits for a slot. Closed-loop users finish together and come back
  together, and admitting 16 × 256-token prompts in one step adds ~82 ms of
  prefill to that step. Real engines spread this out with chunked prefill. It's
  also one reason to test open loop: real users don't arrive in sync.

## Limitations

- The mock is a queueing model, not a GPU. Use it to understand curve shapes
  and to test the client, never to size hardware. Its timing includes asyncio
  sleep overshoot (~1–2 ms per step on macOS), which is why the measured TPOT at
  batch 1 is 10.2 ms rather than the nominal 8.5 ms.
- Prompt length is approximated in words (`--prompt-tokens` words ≈ tokens).
  For exact control, use the model's tokenizer. Prompts are deterministic per
  request index, so a server-side prefix cache can be warmed by repeated runs.
- It runs on a single Python process and uses one connection per request (no
  keep-alive or HTTP/2). That is fine up to a few hundred concurrent streams. For
  more, run several load-generator processes and merge the JSON output, and
  check that the client's CPU isn't the bottleneck.
- Without `usage` in the stream, output tokens are counted as content chunks,
  and TPOT is understated if the server batches tokens per chunk.
- No warm-up phase or steady-state trimming. Discard the first and last few
  seconds yourself when the test is short relative to the queue drain time.

## Next
- Trace replay from production logs (arrival times plus prompt/output lengths)
  instead of a synthetic Poisson process.
- Pull `vllm:num_requests_waiting` and KV-cache usage from `/metrics` during the
  run and print them next to the latency numbers.
- Search automatically for the max rate that meets the SLO at a target
  attainment (e.g. 99%).
