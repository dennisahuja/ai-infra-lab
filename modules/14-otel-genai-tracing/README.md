# 14 · OTel GenAI tracing

**Question it answers:** *We want one trace per LLM call, plus TTFT, token and
error dashboards built on OpenTelemetry. What does the instrumentation have to
get right for streaming responses, retries and cancelled streams, so that the
dashboards show what users actually experienced?*

Generic HTTP instrumentation produces one span per `POST /v1/chat/completions`
attempt. For streaming LLM calls, that span is wrong in three ways that you
can measure. On the same 5,000-request workload (numbers below), a naive
wrapper:
- **reports an error rate 8.4× too high**: 5.38% against a true 0.64%, because
  every retried 429 becomes an error span;
- **understates p99 TTFT by 42.6%**: 0.625 s against 1.089 s, because retry
  backoff falls between spans;
- **silently drops 9.3% of traces**: every stream the user abandoned.

This module instruments OpenAI-compatible chat calls according to the
**OpenTelemetry GenAI semantic conventions** and ships a conformance checker
you can run in CI.

Source: [`genaitrace.py`](genaitrace.py). Tests: [`test_genaitrace.py`](test_genaitrace.py).
Dependency: `opentelemetry-sdk` (the real SDK; spans and metrics are checked
through its in-memory exporter and reader).

> **Which spec.** The GenAI conventions moved out of `open-telemetry/semantic-conventions`
> into [`open-telemetry/semantic-conventions-genai`](https://github.com/open-telemetry/semantic-conventions-genai),
> released as v0.1.0, and renamed a lot along the way. This module follows `main` at
> `56cac97` (Dec 2026). If you remember `gen_ai.system`, `gen_ai.client.token.usage`
> or `gen_ai.server.time_to_first_token`, those are the old names. The client
> metrics are now `gen_ai.client.inference.*`, and every one is still at
> *Development* stability, so pin the version you emit.

## Approach

### One span per logical operation
Span `gen_ai.client.inference`, named `{gen_ai.operation.name} {gen_ai.request.model}`
(for example `chat llama-3.1-8b-instruct`), kind `CLIENT`. The spec says the span covers
the operation *as observed by the caller, including automatic retries*. So the retry
loop (429/5xx, exponential backoff) runs **inside** the span:

```
span start ─ 429 (0.03s) ─ backoff 0.5s ─ headers (0.03s) ─ prefill 0.25s ─ first chunk ─ … ─ span end
            └──────────────── time_to_first_chunk = 0.81s ────────────────┘
```

Streams are only retried *before* the first chunk. Once output reaches the
caller, a replay would show the user the same text twice.

### What counts as the first chunk
`gen_ai.response.time_to_first_chunk` and the `time_to_first_chunk` metric start at
the first **decoded event that carries new, non-empty output**: text, refusal,
reasoning, or a tool-call name or arguments. The spec says explicitly that role-only
starts, usage-only events, keep-alives and finish markers are not chunks. OpenAI's
first streamed delta is typically `{"role": "assistant", "content": ""}`. If a gateway
flushes that event before prefill finishes, a wrapper that times the first SSE event
is really measuring time-to-headers. `is_output_chunk()` encodes the rule.
`time_per_output_chunk` is recorded for every output chunk after the first one.

### How streaming spans end
`TracedStream` owns the span and ends it exactly once:

| How the stream ends | finish_reasons | status | error.type |
|---|---|---|---|
| exhausted normally | provider's (e.g. `["stop"]`) | UNSET | — |
| caller `close()`, `with` exit, or drop | `["interrupted"]` for missing choices | UNSET | — |
| provider error mid-stream | `["error"]` for missing choices | ERROR | exception class |
| HTTP error before any response | *omitted* | ERROR | status code (`"429"`) |

The common bug: a generator wrapper that ends the span after its `for` loop and
inside `except Exception`. When the caller abandons the stream, Python closes the
generator with `GeneratorExit`, which is a `BaseException`, so neither path runs.
**The span never ends and is never exported.** Abandoned streams are usually the
long generations, so the traces you lose are the most expensive ones.

### Tokens
`gen_ai.usage.*` comes from the provider's final usage event (OpenAI:
`stream_options={"include_usage": true}`) and is never estimated. Cached prompt
tokens map to `gen_ai.usage.cache_read.input_tokens`, reasoning tokens to
`gen_ai.usage.reasoning.output_tokens`, and both are omitted when zero. Metrics follow
the spec's split:
- `gen_ai.client.inference.usage.{input,output}_tokens`: **counters**, with
  `gen_ai.token.modality`, strictly positive contributions only. Use these for cost.
- `gen_ai.client.inference.operation.{input,output}_tokens`: **histograms**, one
  observation per operation, including failed and cached ones (value `0`). Use
  these for size distributions.
- Bucket boundaries use the advised values: `[0.01 … 60]` s for durations,
  `[1, 4, 16, … 67108864]` for tokens. They go in as `explicit_bucket_boundaries_advisory`,
  so the views stay correct without extra configuration.

### Cache hits
When a response cache serves the whole response, the span gets `gen_ai.response.cached=true`
and **no** `gen_ai.usage.*`, and the usage counters stay untouched. Otherwise a cache
hit re-counts tokens from the original call and your cost dashboard double-bills.
The duration metric is still recorded, tagged `gen_ai.response.cached=true`.

### Content capture is opt-in and structured
`gen_ai.input.messages` and `gen_ai.output.messages` are only recorded with
`capture_content=True`. They follow the spec's parts schema
(`{"role", "parts": [{"type": "text", "content"}], "finish_reason"}`) and are recorded
as **structured AnyValue, not a JSON string**. The spec says instrumentations SHOULD NOT
serialize them, and opentelemetry-sdk 1.46 accepts maps and sequences as attribute values.

### Conformance checker
`check_span(span)` returns the violations for one finished inference span: required
attributes, span kind, span name, integer token types, `server.port` alongside
`server.address`, `error.type` ⇔ ERROR status, number of finish reasons vs.
`choice.count`, no usage on cached spans, TTFC only on streaming spans, and
content attributes that aren't JSON strings. Point it at an `InMemorySpanExporter`
in your service's tests and instrumentation regressions fail CI.

## Usage

```bash
uv run python modules/14-otel-genai-tracing/genaitrace.py demo
uv run python modules/14-otel-genai-tracing/genaitrace.py compare --n 5000 --seed 7
```

The simulations run on a virtual clock, so they are deterministic and finish in a
few seconds while still producing real SDK spans and metrics.

### `demo`: one streaming call through a 429 and a retry (real output)

```
span: 'chat llama-3.1-8b-instruct' kind=CLIENT duration=0.890s (one 429 retried after 0.5s backoff)
{
  "gen_ai.operation.name": "chat",
  "gen_ai.provider.name": "openai",
  "gen_ai.request.model": "llama-3.1-8b-instruct",
  "server.address": "llm.internal",
  "server.port": 443,
  "gen_ai.request.stream": true,
  "gen_ai.request.max_tokens": 64,
  "gen_ai.request.temperature": 0.2,
  "gen_ai.input.messages": [
    {
      "role": "user",
      "parts": [
        {
          "type": "text",
          "content": "Say hi"
        }
      ]
    }
  ],
  "gen_ai.response.time_to_first_chunk": 0.81,
  "gen_ai.response.id": "chatcmpl-000002",
  "gen_ai.response.model": "llama-3.1-8b-instruct-2026-11",
  "gen_ai.response.finish_reasons": [
    "stop"
  ],
  "gen_ai.usage.input_tokens": 42,
  "gen_ai.usage.output_tokens": 5,
  "gen_ai.usage.cache_read.input_tokens": 32,
  "gen_ai.output.messages": [
    {
      "role": "assistant",
      "parts": [
        {
          "type": "text",
          "content": "tok tok tok tok tok "
        }
      ],
      "finish_reason": "stop"
    }
  ]
}
conformance problems: []

metrics:
  gen_ai.client.inference.time_to_first_chunk [s] count=1 sum=0.810 buckets=duration
  gen_ai.client.inference.time_per_output_chunk [s] count=4 sum=0.080 buckets=duration
  gen_ai.client.inference.duration [s] count=1 sum=0.890 buckets=duration
  gen_ai.client.inference.operation.input_tokens [{token}] count=1 sum=42.000 buckets=token
  gen_ai.client.inference.operation.output_tokens [{token}] count=1 sum=5.000 buckets=token
  gen_ai.client.inference.usage.input_tokens [{token}] 42
  gen_ai.client.inference.usage.output_tokens [{token}] 5
```

### `compare`: the same workload through three instrumentations (real output)
`naive` is per-attempt spans with TTFT at the first SSE event and the
generator-ending bug. `naive-chunk` fixes the chunk rule but keeps per-attempt spans.

```
workload: 5000 requests, seed 7, 80% streaming, 429 p=0.04/attempt, mid-stream break p=0.01, abandon p<=0.15
truth:    5000 logical requests, 32 failed, 3979 streams, 466 abandoned, 950,990 output tokens billed
truth:    user-perceived TTFT p50 0.384s  p99 1.089s (first output chunk, incl. retries)

impl         spans err spans  TTFT p50  TTFT p99  dur p99  out tokens nonconform
semconv       5000        32    0.384s    1.089s   19.39s     895,596          0
naive         4758       256    0.030s    0.030s   19.78s     895,596       4758
naive-chunk   4758       256    0.375s    0.625s   19.78s     895,596       4758

semconv: 466 spans ended as finish_reason=interrupted (no error); unrecorded output tokens 55,394 (5.8% of billed)
naive:   466 abandoned-stream spans never ended (never exported); 224 error spans for retried 429s the caller never saw; unrecorded output tokens 55,394 (5.8% of billed)
```

Reading it:
- **semconv** matches ground truth exactly: one span per request, 32 error spans for
  32 user-visible failures, and TTFT percentiles identical to what the simulated
  user measured.
- **naive** has 4,758 spans: 5,000 requests, plus 224 retried attempts, minus 466
  abandoned streams. Its error rate is 256/4,758 = **5.38%** against a true 0.64%.
  An SLO burn-rate alert ([module 05](../05-slo-burn-rate)) built on these spans
  would page on retries the client absorbed. Its TTFT is the 30 ms header time.
- **naive-chunk** gets p50 about right (0.375 s against 0.384 s), but p99 is 0.625 s
  against a true **1.089 s**. The tail is exactly the requests that sat in 429
  backoff, and per-attempt spans cut them out.
- **Both designs miss 5.8% of billed output tokens.** Abandoned streams never receive
  the usage event. The spec accepts this ("these counts can be lower than the tokens
  actually used"), but your cost dashboard should be reconciled against provider
  billing rather than trusted to the cent.

## Takeaways
- **Trace the operation, not the HTTP request.** Whatever the user waited through
  (auth, retries, backoff) belongs inside the span and inside TTFT. Per-attempt spans
  make the p99 look better precisely when the provider is throttling you.
- **Treat cancellation as a first-class outcome.** `interrupted` with no error status
  means "the user stopped reading". It is neither a failure nor something you can
  safely drop. Watch the rate of interrupted streams: it is a product signal.
- **Count tokens with counters, describe sizes with histograms.** The split lets you
  sum tokens exactly across cached and failed calls without polluting the per-request
  distribution, and the reverse holds too.
- **The conventions are still moving.** Every GenAI metric is *Development*, and
  names changed again in the move to the new repo. A conformance check in CI is
  cheap insurance when you upgrade an instrumentation library.

## Limitations
- Chat completions only (OpenAI Chat Completions shape). No embeddings, Responses
  API, tool-execution or agent spans, and no `gen_ai.client.inference.operation.details`
  or exception log events.
- Simulated provider. Latencies, the 4% 429 rate and abandonment rates are
  assumptions. They are useful for showing *how* instrumentation distorts the
  numbers, not for predicting your own magnitudes. The role-event-before-prefill
  flush is the scenario where first-event TTFT fails worst; providers that emit the
  role delta together with the first token shrink that gap.
- The cache key is exact-match on model, messages and sampling params. See
  [module 06](../06-semantic-cache) for semantic caching.
- `__del__` is a CPython fallback for dropped streams. Prefer `with` or an explicit
  `close()`. Other runtimes may finalize late.
- No OTLP exporter wiring or Collector config yet (see Next).

## Next
- Collector config: tail sampling that keeps every ERROR and `interrupted` span plus
  slow TTFT, with redaction of `gen_ai.input.messages`, validated in CI.
- An async (`AsyncIterator`) variant of `TracedStream`.
- Token estimation from chunk counts for abandoned streams, recorded as a separate,
  clearly labeled metric so it never mixes with provider-reported usage.
