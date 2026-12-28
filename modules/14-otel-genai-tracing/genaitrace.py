"""OpenTelemetry GenAI tracing for OpenAI-compatible chat calls.

Follows the GenAI semantic conventions in open-telemetry/semantic-conventions-genai
(span `gen_ai.client.inference`, metrics `gen_ai.client.inference.*`). Covers what
generic HTTP instrumentation gets wrong for LLM calls:

- one span per *logical* operation, covering retries and backoff
- streaming spans that end on exhaustion, on error, *and* when the caller abandons
  the stream (finish reason `interrupted`, no error)
- time-to-first-chunk measured at the first chunk carrying output, not at the first
  SSE event (role-only and usage-only events are not chunks)
- token usage taken from the provider's final usage event, never guessed
- cache hits marked `gen_ai.response.cached` with no usage attributes
- message content captured only when opted in, as structured AnyValue

`NaiveInstrumentor` is a deliberately wrong baseline (per-attempt spans, TTFT at the
first event, span ended only when the stream is exhausted) used by `compare`.

Usage:
    python genaitrace.py demo
    python genaitrace.py compare --n 5000 --seed 7
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, Status, StatusCode

SEMCONV_SOURCE = "open-telemetry/semantic-conventions-genai v0.1.0+ (main @ 56cac97)"

# Explicit bucket boundaries advised by the conventions.
DURATION_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)
TOKEN_BUCKETS = (
    1,
    4,
    16,
    64,
    256,
    1024,
    4096,
    16384,
    65536,
    262144,
    1048576,
    4194304,
    16777216,
    67108864,
)

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


# --------------------------------------------------------------------------- clock


class VirtualClock:
    """Deterministic nanosecond clock so simulations are fast and reproducible."""

    def __init__(self, start_ns: int = 1_800_000_000_000_000_000) -> None:
        self.t = start_ns

    def now_ns(self) -> int:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += round(seconds * 1e9)


# ------------------------------------------------------------------ fake provider


class ProviderError(Exception):
    """HTTP error returned by the provider before any output was streamed."""

    def __init__(self, status: int) -> None:
        super().__init__(f"provider returned HTTP {status}")
        self.status = status


class StreamBrokenError(Exception):
    """The connection dropped in the middle of a streamed response."""


@dataclass
class Behaviour:
    """What the fake provider does for one attempt."""

    fail_status: int | None = None  # HTTP error before streaming
    break_after: int | None = None  # drop the stream after this many content chunks


@dataclass
class FakeProvider:
    """An OpenAI-compatible chat endpoint driven by a virtual clock.

    Timing per attempt: `header_s` until response headers (the role-only first SSE
    event is flushed here, as some gateways do), then `prefill_s` until the first
    token, then `tpot_s` per output token. One content chunk per token.
    """

    clock: VirtualClock
    header_s: float = 0.03
    prefill_s: float = 0.25
    tpot_s: float = 0.02
    output_tokens: int = 20
    prompt_tokens: int = 100
    cached_prompt_tokens: int = 0
    response_model: str | None = None
    plan: list[Behaviour] = field(default_factory=list)  # one entry per attempt
    calls: int = 0
    streamed_tokens: int = 0  # tokens actually sent, i.e. billed

    def _behaviour(self) -> Behaviour:
        b = self.plan[self.calls] if self.calls < len(self.plan) else Behaviour()
        self.calls += 1
        return b

    def _usage(self, completion: int) -> dict[str, Any]:
        usage: dict[str, Any] = {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": completion,
            "total_tokens": self.prompt_tokens + completion,
        }
        if self.cached_prompt_tokens:
            usage["prompt_tokens_details"] = {"cached_tokens": self.cached_prompt_tokens}
        return usage

    def create(self, **req: Any) -> dict[str, Any] | Iterator[dict[str, Any]]:
        b = self._behaviour()
        self.clock.sleep(self.header_s)
        if b.fail_status is not None:
            raise ProviderError(b.fail_status)
        model = self.response_model or req["model"]
        rid = f"chatcmpl-{self.calls:06d}"
        if not req.get("stream"):
            self.clock.sleep(self.prefill_s + self.tpot_s * self.output_tokens)
            self.streamed_tokens += self.output_tokens
            return {
                "id": rid,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "tok " * self.output_tokens},
                        "finish_reason": "stop",
                    }
                ],
                "usage": self._usage(self.output_tokens),
            }
        include_usage = bool((req.get("stream_options") or {}).get("include_usage"))
        return self._stream(rid, model, b, include_usage)

    def _stream(
        self, rid: str, model: str, b: Behaviour, include_usage: bool
    ) -> Iterator[dict[str, Any]]:
        def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
            return {
                "id": rid,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        yield chunk({"role": "assistant", "content": ""})  # not an output chunk
        self.clock.sleep(self.prefill_s)
        for i in range(self.output_tokens):
            if i:
                self.clock.sleep(self.tpot_s)
            if b.break_after is not None and i == b.break_after:
                raise StreamBrokenError("connection reset by peer")
            self.streamed_tokens += 1
            yield chunk({"content": "tok "})
        yield chunk({}, "stop")
        if include_usage:
            yield {"id": rid, "model": model, "choices": [], "usage": self._usage(i + 1)}


# ---------------------------------------------------------------- instrumentation


def is_output_chunk(chunk: Mapping[str, Any]) -> bool:
    """A chunk carries new, non-empty output (text, refusal, reasoning, tool call).

    Role-only, usage-only and finish-only events are not chunks per the conventions.
    """
    for choice in chunk.get("choices") or ():
        delta = choice.get("delta") or {}
        if delta.get("content") or delta.get("refusal") or delta.get("reasoning_content"):
            return True
        for tc in delta.get("tool_calls") or ():
            fn = tc.get("function") or {}
            if fn.get("name") or fn.get("arguments"):
                return True
    return False


def error_type(exc: BaseException) -> str:
    """Low-cardinality `error.type`: provider status code, else exception class name."""
    if isinstance(exc, ProviderError):
        return str(exc.status)
    if isinstance(exc, TimeoutError):
        return "timeout"
    return type(exc).__qualname__


def to_input_messages(messages: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"role": m["role"], "parts": [{"type": "text", "content": m.get("content") or ""}]}
        for m in messages
    ]


def cache_key(req: Mapping[str, Any]) -> str:
    material = {k: req.get(k) for k in ("model", "messages", "temperature", "top_p", "seed")}
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()


class _Instruments:
    def __init__(self, meter_provider: MeterProvider) -> None:
        m = meter_provider.get_meter("ai-infra-lab.genaitrace", "0.1.0")
        self.duration = m.create_histogram(
            "gen_ai.client.inference.duration",
            unit="s",
            description="GenAI client inference operation duration.",
            explicit_bucket_boundaries_advisory=DURATION_BUCKETS,
        )
        self.ttfc = m.create_histogram(
            "gen_ai.client.inference.time_to_first_chunk",
            unit="s",
            description="Time from the start of the operation to the first output chunk.",
            explicit_bucket_boundaries_advisory=DURATION_BUCKETS,
        )
        self.tpoc = m.create_histogram(
            "gen_ai.client.inference.time_per_output_chunk",
            unit="s",
            description="Time between consecutive output chunks.",
            explicit_bucket_boundaries_advisory=DURATION_BUCKETS,
        )
        self.op_in = m.create_histogram(
            "gen_ai.client.inference.operation.input_tokens",
            unit="{token}",
            description="Input tokens per inference operation.",
            explicit_bucket_boundaries_advisory=TOKEN_BUCKETS,
        )
        self.op_out = m.create_histogram(
            "gen_ai.client.inference.operation.output_tokens",
            unit="{token}",
            description="Output tokens per inference operation.",
            explicit_bucket_boundaries_advisory=TOKEN_BUCKETS,
        )
        self.usage_in = m.create_counter(
            "gen_ai.client.inference.usage.input_tokens",
            unit="{token}",
            description="Input tokens used, including cached tokens.",
        )
        self.usage_out = m.create_counter(
            "gen_ai.client.inference.usage.output_tokens",
            unit="{token}",
            description="Output tokens used, including reasoning tokens.",
        )


class _Operation:
    """State for one logical inference operation (one span)."""

    def __init__(self, inst: GenAIInstrumentor, req: Mapping[str, Any]) -> None:
        self.inst = inst
        self.req = req
        self.stream = bool(req.get("stream"))
        self.n = int(req.get("n") or 1)
        self.start_ns = inst.clock.now_ns()
        model = req.get("model")
        name = f"chat {model}" if model else "chat"
        self.base: dict[str, Any] = {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": inst.provider_name,
        }
        if model:
            self.base["gen_ai.request.model"] = model
        if inst.server_address:
            self.base["server.address"] = inst.server_address
            if inst.server_port:
                self.base["server.port"] = inst.server_port
        self.span = inst.tracer.start_span(
            name,
            kind=SpanKind.CLIENT,
            attributes={**self.base, **self._request_attrs()},
            start_time=self.start_ns,
        )
        self.response_model: str | None = None
        self.usage: Mapping[str, Any] | None = None
        self.finish: dict[int, str] = {}
        self.first_chunk_ns: int | None = None
        self.last_chunk_ns: int | None = None
        self.text: dict[int, list[str]] = {}
        self.started = False  # any response or chunk received
        self.ended = False

    def _request_attrs(self) -> dict[str, Any]:
        r, a = self.req, {}
        if self.stream:
            a["gen_ai.request.stream"] = True
        for key, attr in (
            ("max_tokens", "gen_ai.request.max_tokens"),
            ("max_completion_tokens", "gen_ai.request.max_tokens"),
            ("temperature", "gen_ai.request.temperature"),
            ("top_p", "gen_ai.request.top_p"),
            ("seed", "gen_ai.request.seed"),
            ("frequency_penalty", "gen_ai.request.frequency_penalty"),
            ("presence_penalty", "gen_ai.request.presence_penalty"),
            ("service_tier", "gen_ai.request.service_tier"),
        ):
            if r.get(key) is not None:
                a[attr] = r[key]
        if self.n != 1:
            a["gen_ai.request.choice.count"] = self.n
        stop = r.get("stop")
        if stop:
            a["gen_ai.request.stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
        if self.inst.capture_content and r.get("messages"):
            a["gen_ai.input.messages"] = to_input_messages(r["messages"])
        return a

    # -- response handling -------------------------------------------------------

    def on_response(self, resp: Mapping[str, Any]) -> None:
        self.started = True
        self.response_model = resp.get("model") or self.response_model
        if resp.get("id"):
            self.span.set_attribute("gen_ai.response.id", resp["id"])
        if resp.get("usage"):
            self.usage = resp["usage"]
        for ch in resp.get("choices") or ():
            idx = ch.get("index", 0)
            if ch.get("finish_reason"):
                self.finish[idx] = ch["finish_reason"]
            content = (ch.get("message") or {}).get("content")
            if content:
                self.text.setdefault(idx, []).append(content)

    def on_chunk(self, chunk: Mapping[str, Any]) -> None:
        now = self.inst.clock.now_ns()
        self.started = True
        if chunk.get("id"):
            self.span.set_attribute("gen_ai.response.id", chunk["id"])
        self.response_model = chunk.get("model") or self.response_model
        if chunk.get("usage"):
            self.usage = chunk["usage"]
        for ch in chunk.get("choices") or ():
            idx = ch.get("index", 0)
            if ch.get("finish_reason"):
                self.finish[idx] = ch["finish_reason"]
            content = (ch.get("delta") or {}).get("content")
            if content:
                self.text.setdefault(idx, []).append(content)
        if is_output_chunk(chunk):
            attrs = self._metric_attrs()
            if self.first_chunk_ns is None:
                self.first_chunk_ns = now
                ttfc = (now - self.start_ns) / 1e9
                self.span.set_attribute("gen_ai.response.time_to_first_chunk", ttfc)
                self.inst.m.ttfc.record(ttfc, attrs)
            else:
                self.inst.m.tpoc.record((now - self.last_chunk_ns) / 1e9, attrs)
            self.last_chunk_ns = now

    # -- ending ------------------------------------------------------------------

    def _metric_attrs(self, err: str | None = None, cached: bool = False) -> dict[str, Any]:
        a = dict(self.base)
        if self.response_model:
            a["gen_ai.response.model"] = self.response_model
        if err:
            a["error.type"] = err
        if cached:
            a["gen_ai.response.cached"] = True
        return a

    def end(
        self,
        *,
        exc: BaseException | None = None,
        interrupted: bool = False,
        cached: bool = False,
    ) -> None:
        if self.ended:
            return
        self.ended = True
        span, m = self.span, self.inst.m
        err = error_type(exc) if exc is not None else None
        if self.response_model:
            span.set_attribute("gen_ai.response.model", self.response_model)
        missing = "error" if exc is not None else "interrupted"
        # no finish reasons for calls that failed before any response arrived
        if self.finish or interrupted or (exc is not None and self.started):
            reasons = [self.finish.get(i, missing) for i in range(self.n)]
            span.set_attribute("gen_ai.response.finish_reasons", reasons)
        in_tok = out_tok = 0
        if cached:
            span.set_attribute("gen_ai.response.cached", True)
        elif self.usage:
            in_tok = int(self.usage.get("prompt_tokens") or 0)
            out_tok = int(self.usage.get("completion_tokens") or 0)
            span.set_attribute("gen_ai.usage.input_tokens", in_tok)
            span.set_attribute("gen_ai.usage.output_tokens", out_tok)
            cached_in = (self.usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            if cached_in:
                span.set_attribute("gen_ai.usage.cache_read.input_tokens", int(cached_in))
            reasoning = (self.usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            if reasoning:
                span.set_attribute("gen_ai.usage.reasoning.output_tokens", int(reasoning))
        if self.inst.capture_content and self.text:
            span.set_attribute(
                "gen_ai.output.messages",
                [
                    {
                        "role": "assistant",
                        "parts": [{"type": "text", "content": "".join(self.text[i])}],
                        "finish_reason": self.finish.get(i, missing),
                    }
                    for i in sorted(self.text)
                ],
            )
        if exc is not None:
            span.set_attribute("error.type", err)
            span.record_exception(exc, timestamp=self.inst.clock.now_ns())
            span.set_status(Status(StatusCode.ERROR, str(exc)))
        end_ns = self.inst.clock.now_ns()
        attrs = self._metric_attrs(err)
        m.duration.record((end_ns - self.start_ns) / 1e9, self._metric_attrs(err, cached))
        m.op_in.record(in_tok, attrs)
        m.op_out.record(out_tok, attrs)
        tok_attrs = {**attrs, "gen_ai.token.modality": "text"}
        if in_tok > 0:  # counters take strictly positive contributions only
            m.usage_in.add(in_tok, tok_attrs)
        if out_tok > 0:
            m.usage_out.add(out_tok, tok_attrs)
        span.end(end_time=end_ns)


class TracedStream:
    """Iterator over provider chunks that owns the span until the stream is done.

    The span ends exactly once: on exhaustion, on a provider error, on `close()`,
    on leaving a `with` block, or (CPython fallback) when the stream is dropped.
    """

    def __init__(self, op: _Operation, inner: Iterator[dict[str, Any]]) -> None:
        self._op = op
        self._inner = inner

    def __iter__(self) -> TracedStream:
        return self

    def __next__(self) -> dict[str, Any]:
        if self._op.ended:
            raise StopIteration
        try:
            chunk = next(self._inner)
        except StopIteration:
            self._op.end()
            raise
        except Exception as exc:
            self._op.end(exc=exc)
            raise
        self._op.on_chunk(chunk)
        return chunk

    def close(self) -> None:
        if self._op.ended:
            return
        close = getattr(self._inner, "close", None)
        if close is not None:
            close()
        self._op.end(interrupted=True)

    def __enter__(self) -> TracedStream:
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> None:
        if exc is not None and not self._op.ended:
            self._op.end(exc=exc)
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):  # never raise from a finalizer
            self.close()


class GenAIInstrumentor:
    """Wraps an OpenAI-style `create(**request)` callable with GenAI telemetry."""

    def __init__(
        self,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        *,
        provider_name: str = "openai",
        server_address: str | None = None,
        server_port: int | None = None,
        capture_content: bool = False,
        max_retries: int = 2,
        backoff_s: float = 0.5,
        cache: dict[str, dict[str, Any]] | None = None,
        clock: VirtualClock | None = None,
    ) -> None:
        self.tracer = tracer_provider.get_tracer("ai-infra-lab.genaitrace", "0.1.0")
        self.m = _Instruments(meter_provider)
        self.provider_name = provider_name
        self.server_address = server_address
        self.server_port = server_port
        self.capture_content = capture_content
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.cache = cache
        self.clock = clock or VirtualClock()

    def chat(self, create: Callable[..., Any], **req: Any) -> dict[str, Any] | TracedStream:
        op = _Operation(self, req)
        key = cache_key(req) if self.cache is not None and not op.stream else None
        if key is not None and key in self.cache:
            resp = self.cache[key]
            op.on_response(resp)
            op.end(cached=True)
            return resp
        attempt = 0
        while True:
            try:
                result = create(**req)
                break
            except ProviderError as exc:
                if exc.status in RETRYABLE_STATUS and attempt < self.max_retries:
                    self.clock.sleep(self.backoff_s * 2**attempt)
                    attempt += 1
                    continue
                op.end(exc=exc)
                raise
            except Exception as exc:
                op.end(exc=exc)
                raise
        if op.stream:
            return TracedStream(op, iter(result))
        op.on_response(result)
        op.end()
        if key is not None:
            self.cache[key] = result
        return result


class NaiveInstrumentor:
    """The common first attempt. Wrong on purpose; see the README.

    - one span per HTTP attempt (retries live in the caller, above the span)
    - TTFT taken at the first SSE event, whatever it carries (`ttft_at_first_event`;
      set it False to isolate the per-attempt mistake)
    - the stream span ends only on exhaustion or an `Exception`; an abandoned
      stream raises GeneratorExit (a BaseException), so the span never ends
    """

    def __init__(
        self, tracer_provider: TracerProvider, clock: VirtualClock, ttft_at_first_event: bool = True
    ) -> None:
        self.tracer = tracer_provider.get_tracer("naive", "0.0.1")
        self.clock = clock
        self.ttft_at_first_event = ttft_at_first_event

    def attempt(self, create: Callable[..., Any], **req: Any) -> Any:
        start = self.clock.now_ns()
        span = self.tracer.start_span(
            "POST /v1/chat/completions",
            kind=SpanKind.CLIENT,
            attributes={"llm.model": req.get("model", "")},
            start_time=start,
        )
        try:
            result = create(**req)
        except Exception as exc:
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            span.end(end_time=self.clock.now_ns())
            raise
        if not req.get("stream"):
            span.set_attribute("llm.tokens", result["usage"]["completion_tokens"])
            span.end(end_time=self.clock.now_ns())
            return result
        return self._wrap(span, start, iter(result))

    def _wrap(self, span: Any, start: int, inner: Iterator[Any]) -> Iterator[Any]:
        first = True
        try:
            for chunk in inner:
                if first and (self.ttft_at_first_event or is_output_chunk(chunk)):
                    span.set_attribute("llm.ttft_s", (self.clock.now_ns() - start) / 1e9)
                    first = False
                if chunk.get("usage"):
                    span.set_attribute("llm.tokens", chunk["usage"]["completion_tokens"])
                yield chunk
        except Exception as exc:
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            span.end(end_time=self.clock.now_ns())
            raise
        span.end(end_time=self.clock.now_ns())

    def chat(
        self, create: Callable[..., Any], max_retries: int = 2, backoff_s: float = 0.5, **req: Any
    ) -> Any:
        for attempt in range(max_retries + 1):
            try:
                return self.attempt(create, **req)
            except ProviderError as exc:
                if exc.status not in RETRYABLE_STATUS or attempt == max_retries:
                    raise
                self.clock.sleep(backoff_s * 2**attempt)
        raise AssertionError("unreachable")


# ------------------------------------------------------------------- conformance

REQUIRED = ("gen_ai.operation.name", "gen_ai.provider.name")
INT_ATTRS = (
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
    "gen_ai.usage.cache_read.input_tokens",
    "gen_ai.usage.reasoning.output_tokens",
    "gen_ai.request.max_tokens",
    "gen_ai.request.seed",
    "gen_ai.request.choice.count",
    "server.port",
)


def check_span(span: ReadableSpan) -> list[str]:
    """Return the GenAI convention violations for one finished inference span."""
    a = dict(span.attributes or {})
    problems = [f"missing required {k}" for k in REQUIRED if k not in a]
    if span.kind is not SpanKind.CLIENT:
        problems.append(f"span kind {span.kind.name}, want CLIENT")
    op, model = a.get("gen_ai.operation.name"), a.get("gen_ai.request.model")
    want = f"{op} {model}" if op and model else op
    if want and span.name != want:
        problems.append(f"span name {span.name!r}, want {want!r}")
    for k in INT_ATTRS:
        if k in a and (not isinstance(a[k], int) or isinstance(a[k], bool) or a[k] < 0):
            problems.append(f"{k} must be a non-negative int")
    if "server.address" in a and "server.port" not in a:
        problems.append("server.port is required when server.address is set")
    errored = span.status.status_code is StatusCode.ERROR
    if errored and "error.type" not in a:
        problems.append("error status without error.type")
    if "error.type" in a and not errored:
        problems.append("error.type set but status is not ERROR")
    reasons = a.get("gen_ai.response.finish_reasons")
    if reasons is not None:
        n = a.get("gen_ai.request.choice.count", 1)
        if len(reasons) != n:
            problems.append(f"{len(reasons)} finish reasons for {n} choices")
    if a.get("gen_ai.response.cached") and any(k.startswith("gen_ai.usage.") for k in a):
        problems.append("cached response must not carry gen_ai.usage.*")
    streaming = a.get("gen_ai.request.stream") is True
    if "gen_ai.response.time_to_first_chunk" in a and not streaming:
        problems.append("time_to_first_chunk on a non-streaming request")
    for k in ("gen_ai.input.messages", "gen_ai.output.messages"):
        if isinstance(a.get(k), str):
            problems.append(f"{k} serialized to a JSON string; record structured AnyValue")
    return problems


# -------------------------------------------------------------------- simulation


def pct(values: list[float], q: float) -> float:
    """Nearest-rank percentile; NaN for an empty list."""
    if not values:
        return float("nan")
    s = sorted(values)
    return s[max(0, math.ceil(q * len(s)) - 1)]


@dataclass
class Workload:
    n: int = 5000
    seed: int = 7
    p_429: float = 0.04  # per attempt, before streaming
    p_break: float = 0.01  # stream dies mid-response
    p_abandon: float = 0.15  # user hits stop / client times out mid-stream
    stream_share: float = 0.8


@dataclass
class Truth:
    requests: int = 0
    failed: int = 0  # the caller saw an exception
    streams: int = 0
    abandoned: int = 0
    billed_out: int = 0  # output tokens the provider actually sent
    ttfc: list[float] = field(default_factory=list)  # user-perceived, incl. retries


def _plan(rng: random.Random, w: Workload, stream: bool, out: int) -> list[Behaviour]:
    plan = []
    for _ in range(3):
        if rng.random() < w.p_429:
            plan.append(Behaviour(fail_status=429))
        else:
            brk = rng.randrange(1, out) if stream and rng.random() < w.p_break else None
            plan.append(Behaviour(break_after=brk))
            break
    return plan


IMPLS = ("semconv", "naive", "naive-chunk")


def run_workload(w: Workload) -> dict[str, Any]:
    """Drive the same request stream through both instrumentors; return their spans."""
    out: dict[str, Any] = {"truth": Truth()}
    for impl in IMPLS:
        rng = random.Random(w.seed)
        clock = VirtualClock()
        exporter = InMemorySpanExporter()
        tp = TracerProvider()
        tp.add_span_processor(SimpleSpanProcessor(exporter))
        reader = InMemoryMetricReader()
        mp = MeterProvider(metric_readers=[reader])
        good = GenAIInstrumentor(
            tp, mp, server_address="llm.internal", server_port=443, clock=clock
        )
        naive = NaiveInstrumentor(tp, clock, ttft_at_first_event=impl == "naive")
        truth = Truth() if impl == "semconv" else None
        for _ in range(w.n):
            stream = rng.random() < w.stream_share
            n_out = int(rng.lognormvariate(5.0, 0.8)) + 2  # median ~150 tokens
            prov = FakeProvider(
                clock,
                prefill_s=rng.uniform(0.08, 0.6),
                tpot_s=rng.uniform(0.012, 0.03),
                output_tokens=n_out,
                prompt_tokens=rng.randint(50, 3000),
                plan=_plan(rng, w, stream, n_out),
            )
            # long answers are the ones users abandon
            abandon_at = (
                rng.randrange(1, n_out)
                if stream and rng.random() < w.p_abandon * min(1.0, n_out / 150)
                else None
            )
            req = {
                "model": "llama-3.1-8b-instruct",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1024,
            }
            if stream:
                req |= {"stream": True, "stream_options": {"include_usage": True}}
            t0 = clock.now_ns()
            first: int | None = None
            failed = abandoned = False
            try:
                res = (good.chat if impl == "semconv" else naive.chat)(prov.create, **req)
                if stream:
                    seen = 0
                    for ch in res:
                        if is_output_chunk(ch):
                            first = first or clock.now_ns()
                            seen += 1
                            if abandon_at is not None and seen == abandon_at:
                                abandoned = True
                                break
                    del res  # caller drops the stream, as most code does
            except (ProviderError, StreamBrokenError):
                failed = True
            clock.sleep(0.001)
            if truth is not None:
                truth.requests += 1
                truth.failed += failed
                truth.streams += stream
                truth.abandoned += abandoned
                truth.billed_out += prov.streamed_tokens
                if first is not None:
                    truth.ttfc.append((first - t0) / 1e9)
        if truth is not None:
            out["truth"] = truth
        out[impl] = {"spans": list(exporter.get_finished_spans()), "metrics": reader}
    return out


def _summarize(name: str, spans: list[ReadableSpan], ttfc_key: str, tok_key: str) -> dict:
    ttfc = [s.attributes[ttfc_key] for s in spans if ttfc_key in s.attributes]
    dur = [(s.end_time - s.start_time) / 1e9 for s in spans]
    return {
        "impl": name,
        "spans": len(spans),
        "error_spans": sum(s.status.status_code is StatusCode.ERROR for s in spans),
        "ttfc_p50": pct(ttfc, 0.50),
        "ttfc_p99": pct(ttfc, 0.99),
        "dur_p99": pct(dur, 0.99),
        "out_tokens": sum(int(s.attributes.get(tok_key, 0)) for s in spans),
    }


def compare(w: Workload) -> dict[str, Any]:
    r = run_workload(w)
    t: Truth = r["truth"]
    good = _summarize(
        "semconv",
        r["semconv"]["spans"],
        "gen_ai.response.time_to_first_chunk",
        "gen_ai.usage.output_tokens",
    )
    rows = [good] + [
        _summarize(impl, r[impl]["spans"], "llm.ttft_s", "llm.tokens") for impl in IMPLS[1:]
    ]
    for row in rows:
        row["violations"] = sum(bool(check_span(s)) for s in r[row["impl"]]["spans"])
    interrupted = sum(
        "interrupted" in (s.attributes.get("gen_ai.response.finish_reasons") or ())
        for s in r["semconv"]["spans"]
    )
    return {"workload": w, "truth": t, "rows": rows, "interrupted": interrupted}


def print_compare(res: dict[str, Any]) -> None:
    w, t = res["workload"], res["truth"]
    print(
        f"workload: {w.n} requests, seed {w.seed}, {w.stream_share:.0%} streaming, "
        f"429 p={w.p_429}/attempt, mid-stream break p={w.p_break}, "
        f"abandon p<={w.p_abandon}"
    )
    print(
        f"truth:    {t.requests} logical requests, {t.failed} failed, {t.streams} streams, "
        f"{t.abandoned} abandoned, {t.billed_out:,} output tokens billed"
    )
    print(
        f"truth:    user-perceived TTFT p50 {pct(t.ttfc, 0.5):.3f}s  "
        f"p99 {pct(t.ttfc, 0.99):.3f}s (first output chunk, incl. retries)\n"
    )
    hdr = (
        "impl",
        "spans",
        "err spans",
        "TTFT p50",
        "TTFT p99",
        "dur p99",
        "out tokens",
        "nonconform",
    )
    print("{:<11} {:>6} {:>9} {:>9} {:>9} {:>8} {:>11} {:>10}".format(*hdr))
    for row in res["rows"]:
        print(
            f"{row['impl']:<11} {row['spans']:>6} {row['error_spans']:>9} "
            f"{row['ttfc_p50']:>8.3f}s {row['ttfc_p99']:>8.3f}s {row['dur_p99']:>7.2f}s "
            f"{row['out_tokens']:>11,} {row['violations']:>10}"
        )
    good, naive = res["rows"][:2]
    print(
        f"\nsemconv: {res['interrupted']} spans ended as finish_reason=interrupted "
        f"(no error); unrecorded output tokens {t.billed_out - good['out_tokens']:,} "
        f"({1 - good['out_tokens'] / t.billed_out:.1%} of billed)"
    )
    print(
        f"naive:   {t.abandoned} abandoned-stream spans never ended (never exported); "
        f"{naive['error_spans'] - t.failed} error spans for retried 429s the caller never saw; "
        f"unrecorded output tokens {t.billed_out - naive['out_tokens']:,} "
        f"({1 - naive['out_tokens'] / t.billed_out:.1%} of billed)"
    )


# -------------------------------------------------------------------------- demo


def demo() -> None:
    clock = VirtualClock()
    exporter = InMemorySpanExporter()
    tp = TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    mp = MeterProvider(metric_readers=[reader])
    inst = GenAIInstrumentor(
        tp, mp, server_address="llm.internal", server_port=443, clock=clock, capture_content=True
    )
    prov = FakeProvider(
        clock,
        output_tokens=5,
        prompt_tokens=42,
        cached_prompt_tokens=32,
        response_model="llama-3.1-8b-instruct-2026-11",
        plan=[Behaviour(fail_status=429)],
    )
    req = {
        "model": "llama-3.1-8b-instruct",
        "messages": [{"role": "user", "content": "Say hi"}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 64,
        "temperature": 0.2,
    }
    with inst.chat(prov.create, **req) as stream:
        for _ in stream:
            pass
    (span,) = exporter.get_finished_spans()
    print(
        f"span: {span.name!r} kind={span.kind.name} "
        f"duration={(span.end_time - span.start_time) / 1e9:.3f}s "
        f"(one 429 retried after 0.5s backoff)"
    )
    print(json.dumps(dict(span.attributes), indent=2, default=list))
    print(f"conformance problems: {check_span(span)}")
    print("\nmetrics:")
    for rm in reader.get_metrics_data().resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                for dp in metric.data.data_points:
                    val = getattr(dp, "value", None)
                    if val is None:
                        val = f"count={dp.count} sum={dp.sum:.3f}"
                        bounds = tuple(dp.explicit_bounds)
                        tag = "duration" if bounds == DURATION_BUCKETS else "token"
                        val += f" buckets={tag}"
                    print(f"  {metric.name} [{metric.unit}] {val}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="trace one streaming call and print the span and metrics")
    c = sub.add_parser("compare", help="semconv vs naive instrumentation on one workload")
    c.add_argument("--n", type=int, default=5000)
    c.add_argument("--seed", type=int, default=7)
    c.add_argument("--p-abandon", type=float, default=0.15)
    args = ap.parse_args(argv)
    if args.cmd == "demo":
        demo()
    else:
        print_compare(compare(Workload(n=args.n, seed=args.seed, p_abandon=args.p_abandon)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
