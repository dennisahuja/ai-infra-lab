import gc
import json
import sys
from pathlib import Path

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, Status, StatusCode

sys.path.insert(0, str(Path(__file__).parent))

import genaitrace as gt  # noqa: E402

MODEL = "llama-3.1-8b-instruct"


class Rig:
    def __init__(self, **kw):
        self.clock = gt.VirtualClock()
        self.exporter = InMemorySpanExporter()
        tp = TracerProvider()
        tp.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.tp = tp
        self.reader = InMemoryMetricReader()
        mp = MeterProvider(metric_readers=[self.reader])
        kw.setdefault("server_address", "llm.internal")
        kw.setdefault("server_port", 443)
        self.inst = gt.GenAIInstrumentor(tp, mp, clock=self.clock, **kw)

    def provider(self, **kw):
        return gt.FakeProvider(self.clock, **kw)

    def spans(self):
        return list(self.exporter.get_finished_spans())

    def span(self):
        (s,) = self.spans()
        return s

    def points(self, name):
        data = self.reader.get_metrics_data()
        if data is None:
            return []
        out = []
        for rm in data.resource_metrics:
            for sm in rm.scope_metrics:
                for m in sm.metrics:
                    if m.name == name:
                        out.extend(m.data.data_points)
        return out


def req(stream=False, usage=True, **kw):
    r = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], **kw}
    if stream:
        r["stream"] = True
        if usage:
            r["stream_options"] = {"include_usage": True}
    return r


def drain(stream):
    return list(stream)


# ------------------------------------------------------------------ chunk rules


@pytest.mark.parametrize(
    "chunk",
    [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1"}]}}]},
        {},
    ],
)
def test_non_output_events_are_not_chunks(chunk):
    assert not gt.is_output_chunk(chunk)


@pytest.mark.parametrize(
    "delta",
    [
        {"content": "x"},
        {"refusal": "no"},
        {"reasoning_content": "thinking"},
        {"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]},
        {"tool_calls": [{"index": 0, "function": {"name": "get_weather"}}]},
    ],
)
def test_output_events_are_chunks(delta):
    assert gt.is_output_chunk({"choices": [{"index": 0, "delta": delta}]})


# ------------------------------------------------------------- non-streaming


def test_non_streaming_span_follows_conventions():
    rig = Rig()
    prov = rig.provider(output_tokens=10, prompt_tokens=42, response_model=MODEL + "-0613")
    resp = rig.inst.chat(
        prov.create, **req(max_tokens=64, temperature=0.2, top_p=0.9, seed=7, stop="END")
    )
    assert resp["choices"][0]["finish_reason"] == "stop"
    s = rig.span()
    a = dict(s.attributes)
    assert s.name == f"chat {MODEL}"
    assert s.kind is SpanKind.CLIENT
    assert a["gen_ai.operation.name"] == "chat"
    assert a["gen_ai.provider.name"] == "openai"
    assert a["gen_ai.request.model"] == MODEL
    assert a["gen_ai.response.model"] == MODEL + "-0613"
    assert a["gen_ai.request.max_tokens"] == 64
    assert a["gen_ai.request.temperature"] == 0.2
    assert a["gen_ai.request.top_p"] == 0.9
    assert a["gen_ai.request.seed"] == 7
    assert tuple(a["gen_ai.request.stop_sequences"]) == ("END",)
    assert tuple(a["gen_ai.response.finish_reasons"]) == ("stop",)
    assert a["gen_ai.usage.input_tokens"] == 42
    assert a["gen_ai.usage.output_tokens"] == 10
    assert a["server.address"] == "llm.internal" and a["server.port"] == 443
    # streaming-only attributes are absent
    assert "gen_ai.request.stream" not in a
    assert "gen_ai.response.time_to_first_chunk" not in a
    assert "gen_ai.request.choice.count" not in a
    assert s.status.status_code is StatusCode.UNSET
    assert gt.check_span(s) == []
    assert rig.points("gen_ai.client.inference.time_to_first_chunk") == []


def test_metrics_use_advised_buckets_and_match_span_duration():
    rig = Rig()
    rig.inst.chat(rig.provider(output_tokens=10).create, **req())
    s = rig.span()
    (dur,) = rig.points("gen_ai.client.inference.duration")
    assert tuple(dur.explicit_bounds) == gt.DURATION_BUCKETS
    assert dur.count == 1
    assert dur.sum == pytest.approx((s.end_time - s.start_time) / 1e9)
    (op_in,) = rig.points("gen_ai.client.inference.operation.input_tokens")
    assert tuple(op_in.explicit_bounds) == gt.TOKEN_BUCKETS
    (usage_out,) = rig.points("gen_ai.client.inference.usage.output_tokens")
    assert usage_out.value == 10
    assert usage_out.attributes["gen_ai.token.modality"] == "text"
    assert usage_out.attributes["gen_ai.request.model"] == MODEL
    assert usage_out.attributes["server.port"] == 443


def test_cached_and_reasoning_token_details():
    rig = Rig()
    prov = rig.provider(prompt_tokens=100, cached_prompt_tokens=80)
    orig = prov._usage

    def usage(c):
        u = orig(c)
        u["completion_tokens_details"] = {"reasoning_tokens": 7}
        return u

    prov._usage = usage
    rig.inst.chat(prov.create, **req())
    a = rig.span().attributes
    assert a["gen_ai.usage.cache_read.input_tokens"] == 80
    assert a["gen_ai.usage.reasoning.output_tokens"] == 7
    assert a["gen_ai.usage.input_tokens"] == 100  # includes cached tokens


def test_zero_detail_counts_are_omitted():
    rig = Rig()
    rig.inst.chat(rig.provider(cached_prompt_tokens=0).create, **req())
    assert "gen_ai.usage.cache_read.input_tokens" not in rig.span().attributes


# ----------------------------------------------------------------- streaming


def test_ttfc_skips_role_only_event_and_tpoc_per_chunk():
    rig = Rig()
    prov = rig.provider(header_s=0.03, prefill_s=0.25, tpot_s=0.02, output_tokens=5)
    chunks = drain(rig.inst.chat(prov.create, **req(stream=True)))
    assert len(chunks) == 1 + 5 + 1 + 1  # role, 5 tokens, finish, usage
    s = rig.span()
    assert s.attributes["gen_ai.request.stream"] is True
    assert s.attributes["gen_ai.response.time_to_first_chunk"] == pytest.approx(0.28)
    (ttfc,) = rig.points("gen_ai.client.inference.time_to_first_chunk")
    assert ttfc.count == 1 and ttfc.sum == pytest.approx(0.28)
    (tpoc,) = rig.points("gen_ai.client.inference.time_per_output_chunk")
    assert tpoc.count == 4  # every output chunk after the first
    assert tpoc.sum == pytest.approx(0.08)
    assert tpoc.min == pytest.approx(0.02) and tpoc.max == pytest.approx(0.02)
    assert gt.check_span(s) == []


def test_stream_usage_comes_from_final_usage_event():
    rig = Rig()
    drain(rig.inst.chat(rig.provider(output_tokens=7, prompt_tokens=9).create, **req(stream=True)))
    a = rig.span().attributes
    assert a["gen_ai.usage.output_tokens"] == 7
    assert a["gen_ai.usage.input_tokens"] == 9
    assert tuple(a["gen_ai.response.finish_reasons"]) == ("stop",)
    assert a["gen_ai.response.id"].startswith("chatcmpl-")


def test_stream_without_include_usage_records_no_usage():
    rig = Rig()
    drain(rig.inst.chat(rig.provider(output_tokens=7).create, **req(stream=True, usage=False)))
    a = rig.span().attributes
    assert not any(k.startswith("gen_ai.usage.") for k in a)
    # per-operation histograms still get one (zero) observation; counters get none
    (op_out,) = rig.points("gen_ai.client.inference.operation.output_tokens")
    assert op_out.count == 1 and op_out.sum == 0
    assert rig.points("gen_ai.client.inference.usage.output_tokens") == []


def test_close_ends_span_as_interrupted_without_error():
    rig = Rig()
    prov = rig.provider(output_tokens=50)
    stream = rig.inst.chat(prov.create, **req(stream=True))
    for i, _ in enumerate(stream):
        if i == 3:
            break
    assert rig.spans() == []  # still open while the caller holds the stream
    stream.close()
    s = rig.span()
    a = s.attributes
    assert tuple(a["gen_ai.response.finish_reasons"]) == ("interrupted",)
    assert s.status.status_code is StatusCode.UNSET
    assert "error.type" not in a
    assert "gen_ai.usage.output_tokens" not in a  # no usage event arrived
    assert prov.streamed_tokens == 3  # provider generator was closed too
    stream.close()  # idempotent
    assert len(rig.spans()) == 1
    assert list(stream) == []
    assert gt.check_span(s) == []


def test_with_block_exit_interrupts():
    rig = Rig()
    with rig.inst.chat(rig.provider(output_tokens=50).create, **req(stream=True)) as stream:
        next(stream)
        next(stream)
    assert tuple(rig.span().attributes["gen_ai.response.finish_reasons"]) == ("interrupted",)


def test_dropped_stream_still_ends_span():
    rig = Rig()
    stream = rig.inst.chat(rig.provider(output_tokens=50).create, **req(stream=True))
    next(stream)
    del stream
    gc.collect()
    assert tuple(rig.span().attributes["gen_ai.response.finish_reasons"]) == ("interrupted",)


def test_mid_stream_failure_is_error_with_type():
    rig = Rig()
    prov = rig.provider(output_tokens=20, plan=[gt.Behaviour(break_after=5)])
    stream = rig.inst.chat(prov.create, **req(stream=True))
    with pytest.raises(gt.StreamBrokenError):
        drain(stream)
    s = rig.span()
    assert s.status.status_code is StatusCode.ERROR
    assert s.attributes["error.type"] == "StreamBrokenError"
    assert tuple(s.attributes["gen_ai.response.finish_reasons"]) == ("error",)
    assert any(e.name == "exception" for e in s.events)
    (dur,) = rig.points("gen_ai.client.inference.duration")
    assert dur.attributes["error.type"] == "StreamBrokenError"
    assert gt.check_span(s) == []


def test_missing_choice_finish_reasons_are_filled_per_choice():
    rig = Rig()

    def create(**_):
        def gen():
            for idx in (0, 1):
                yield {
                    "id": "x",
                    "model": MODEL,
                    "choices": [{"index": idx, "delta": {"content": "a"}}],
                }
            yield {
                "id": "x",
                "model": MODEL,
                "choices": [{"index": 1, "delta": {}, "finish_reason": "length"}],
            }
            yield {"id": "x", "model": MODEL, "choices": [{"index": 0, "delta": {"content": "b"}}]}

        return gen()

    stream = rig.inst.chat(create, **req(stream=True, n=2))
    next(stream)
    next(stream)
    next(stream)
    stream.close()
    s = rig.span()
    assert s.attributes["gen_ai.request.choice.count"] == 2
    assert tuple(s.attributes["gen_ai.response.finish_reasons"]) == ("interrupted", "length")
    assert gt.check_span(s) == []


# ------------------------------------------------------------------- retries


def test_retries_live_inside_one_span_and_count_toward_ttfc():
    rig = Rig(backoff_s=0.5)
    prov = rig.provider(header_s=0.03, prefill_s=0.25, plan=[gt.Behaviour(fail_status=429)])
    drain(rig.inst.chat(prov.create, **req(stream=True)))
    s = rig.span()
    assert prov.calls == 2
    assert s.status.status_code is StatusCode.UNSET
    # 429 after 0.03s, 0.5s backoff, 0.03s headers, 0.25s prefill
    assert s.attributes["gen_ai.response.time_to_first_chunk"] == pytest.approx(0.81)


def test_retries_exhausted_reports_status_code_without_finish_reasons():
    rig = Rig(max_retries=2, backoff_s=0.1)
    prov = rig.provider(plan=[gt.Behaviour(fail_status=503)] * 3)
    with pytest.raises(gt.ProviderError):
        rig.inst.chat(prov.create, **req())
    s = rig.span()
    assert prov.calls == 3
    assert s.attributes["error.type"] == "503"
    assert "gen_ai.response.finish_reasons" not in s.attributes
    # backoff 0.1 + 0.2 plus three 0.03s header waits
    assert (s.end_time - s.start_time) / 1e9 == pytest.approx(0.39)
    (op_in,) = rig.points("gen_ai.client.inference.operation.input_tokens")
    assert op_in.count == 1 and op_in.sum == 0  # failed ops are still observed
    assert gt.check_span(s) == []


def test_non_retryable_status_fails_fast():
    rig = Rig()
    prov = rig.provider(plan=[gt.Behaviour(fail_status=400)])
    with pytest.raises(gt.ProviderError):
        rig.inst.chat(prov.create, **req())
    assert prov.calls == 1
    assert rig.span().attributes["error.type"] == "400"


def test_unexpected_exception_type_name():
    rig = Rig()

    def create(**_):
        raise TimeoutError("read timed out")

    with pytest.raises(TimeoutError):
        rig.inst.chat(create, **req())
    assert rig.span().attributes["error.type"] == "timeout"


# --------------------------------------------------------------------- cache


def test_cache_hit_marks_cached_and_skips_usage():
    rig = Rig(cache={})
    prov = rig.provider(output_tokens=10, prompt_tokens=40)
    first = rig.inst.chat(prov.create, **req(temperature=0))
    second = rig.inst.chat(prov.create, **req(temperature=0))
    assert first == second and prov.calls == 1
    miss, hit = rig.spans()
    assert "gen_ai.response.cached" not in miss.attributes
    assert hit.attributes["gen_ai.response.cached"] is True
    assert not any(k.startswith("gen_ai.usage.") for k in hit.attributes)
    assert tuple(hit.attributes["gen_ai.response.finish_reasons"]) == ("stop",)
    assert gt.check_span(hit) == []
    (usage_in,) = rig.points("gen_ai.client.inference.usage.input_tokens")
    assert usage_in.value == 40  # not double counted
    (op_in,) = rig.points("gen_ai.client.inference.operation.input_tokens")
    assert op_in.count == 2 and op_in.sum == 40
    durs = rig.points("gen_ai.client.inference.duration")
    assert {bool(d.attributes.get("gen_ai.response.cached")) for d in durs} == {True, False}


def test_cache_key_depends_on_sampling_params():
    assert gt.cache_key(req(temperature=0)) != gt.cache_key(req(temperature=1))
    assert gt.cache_key(req(temperature=0)) == gt.cache_key(req(temperature=0, max_tokens=5))


def test_streams_bypass_cache():
    rig = Rig(cache={})
    prov = rig.provider()
    drain(rig.inst.chat(prov.create, **req(stream=True)))
    drain(rig.inst.chat(prov.create, **req(stream=True)))
    assert prov.calls == 2


# ------------------------------------------------------------------- content


def test_content_not_captured_by_default():
    rig = Rig()
    drain(rig.inst.chat(rig.provider().create, **req(stream=True)))
    a = rig.span().attributes
    assert "gen_ai.input.messages" not in a and "gen_ai.output.messages" not in a


def test_content_captured_as_structured_values_when_opted_in():
    rig = Rig(capture_content=True)
    messages = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
    ]
    drain(
        rig.inst.chat(
            rig.provider(output_tokens=2).create, **req(stream=True) | {"messages": messages}
        )
    )
    a = rig.span().attributes
    inp, out = a["gen_ai.input.messages"], a["gen_ai.output.messages"]
    assert not isinstance(inp, str)
    assert inp[0]["role"] == "system"  # the SDK stores nested sequences as tuples
    assert list(inp[0]["parts"]) == [{"type": "text", "content": "be brief"}]
    assert out[0]["parts"][0]["content"] == "tok tok "
    assert out[0]["finish_reason"] == "stop"
    assert gt.check_span(rig.span()) == []


# --------------------------------------------------------------- conformance


def _span(tp, name, kind=SpanKind.CLIENT, attrs=None, status=None):
    exp = InMemorySpanExporter()
    tp.add_span_processor(SimpleSpanProcessor(exp))
    s = tp.get_tracer("t").start_span(name, kind=kind, attributes=attrs or {})
    if status:
        s.set_status(Status(status))
    s.end()
    return exp.get_finished_spans()[-1]


BASE = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "openai"}


@pytest.mark.parametrize(
    ("name", "kind", "attrs", "status", "needle"),
    [
        ("chat", SpanKind.CLIENT, {"gen_ai.provider.name": "x"}, None, "missing required"),
        ("chat", SpanKind.INTERNAL, BASE, None, "want CLIENT"),
        ("POST /v1/chat", SpanKind.CLIENT, BASE | {"gen_ai.request.model": "m"}, None, "span name"),
        ("chat", SpanKind.CLIENT, BASE, StatusCode.ERROR, "without error.type"),
        ("chat", SpanKind.CLIENT, BASE | {"error.type": "500"}, None, "not ERROR"),
        ("chat", SpanKind.CLIENT, BASE | {"gen_ai.usage.input_tokens": -1}, None, "non-negative"),
        ("chat", SpanKind.CLIENT, BASE | {"server.address": "h"}, None, "server.port"),
        (
            "chat",
            SpanKind.CLIENT,
            BASE | {"gen_ai.response.cached": True, "gen_ai.usage.input_tokens": 3},
            None,
            "cached",
        ),
        (
            "chat",
            SpanKind.CLIENT,
            BASE | {"gen_ai.request.choice.count": 2, "gen_ai.response.finish_reasons": ["stop"]},
            None,
            "finish reasons",
        ),
        (
            "chat",
            SpanKind.CLIENT,
            BASE | {"gen_ai.response.time_to_first_chunk": 0.1},
            None,
            "non-streaming",
        ),
        (
            "chat",
            SpanKind.CLIENT,
            BASE | {"gen_ai.input.messages": json.dumps([{"role": "user"}])},
            None,
            "JSON string",
        ),
    ],
)
def test_check_span_flags_violations(name, kind, attrs, status, needle):
    problems = gt.check_span(_span(TracerProvider(), name, kind, attrs, status))
    assert any(needle in p for p in problems), problems


def test_check_span_accepts_minimal_valid_span():
    assert gt.check_span(_span(TracerProvider(), "chat", attrs=BASE)) == []


# --------------------------------------------------------------------- naive


def test_naive_leaks_abandoned_stream_span():
    rig = Rig()
    naive = gt.NaiveInstrumentor(rig.tp, rig.clock)
    stream = naive.chat(rig.provider(output_tokens=50).create, **req(stream=True))
    next(stream)
    next(stream)
    del stream  # GeneratorExit is a BaseException: `except Exception` never sees it
    gc.collect()
    assert rig.spans() == []


def test_naive_ttft_is_time_to_headers():
    rig = Rig()
    naive = gt.NaiveInstrumentor(rig.tp, rig.clock)
    drain(naive.chat(rig.provider(header_s=0.03, prefill_s=0.4).create, **req(stream=True)))
    assert rig.span().attributes["llm.ttft_s"] == pytest.approx(0.03)


# ------------------------------------------------------------------- compare


@pytest.fixture(scope="module")
def small_compare():
    return gt.compare(gt.Workload(n=800, seed=3))


def test_compare_semconv_matches_ground_truth(small_compare):
    t = small_compare["truth"]
    good = small_compare["rows"][0]
    assert good["impl"] == "semconv"
    assert good["spans"] == t.requests == 800
    assert good["violations"] == 0
    assert good["error_spans"] == t.failed
    assert good["ttfc_p50"] == pytest.approx(gt.pct(t.ttfc, 0.5))
    assert good["ttfc_p99"] == pytest.approx(gt.pct(t.ttfc, 0.99))
    assert small_compare["interrupted"] == t.abandoned > 0


def test_compare_naive_distortions(small_compare):
    t = small_compare["truth"]
    good, naive, chunk = small_compare["rows"]
    assert naive["spans"] == chunk["spans"]
    # one span per attempt, minus every abandoned stream (never ended)
    retried = naive["error_spans"] - t.failed
    assert retried > 0
    assert naive["spans"] == t.requests + retried - t.abandoned
    assert naive["violations"] == naive["spans"]
    assert naive["ttfc_p99"] < 0.1  # header time, not first token
    assert chunk["ttfc_p99"] < good["ttfc_p99"]  # retries and backoff hidden
    # usage-based token accounting misses abandoned streams in both designs
    assert good["out_tokens"] == naive["out_tokens"] < t.billed_out


def test_pct_nearest_rank():
    assert gt.pct([3, 1, 2, 4], 0.5) == 2
    assert gt.pct([3, 1, 2, 4], 0.99) == 4
    assert gt.pct([5], 0.01) == 5
    assert gt.pct([], 0.5) != gt.pct([], 0.5)  # NaN


def test_cli(capsys):
    assert gt.main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "conformance problems: []" in out
    assert "gen_ai.client.inference.time_to_first_chunk [s]" in out
    assert gt.main(["compare", "--n", "300", "--seed", "1"]) == 0
    out = capsys.readouterr().out
    assert "semconv" in out and "naive-chunk" in out
