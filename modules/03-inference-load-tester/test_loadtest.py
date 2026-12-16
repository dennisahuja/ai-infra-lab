import asyncio
import json
import statistics

import pytest
from loadtest import (
    SLO,
    Endpoint,
    RequestResult,
    SSEParser,
    build_payload,
    content_of,
    format_summary,
    iter_body,
    main,
    percentile,
    poisson_arrivals,
    run_closed_loop,
    run_open_loop,
    send_request,
    summarize,
    synthetic_prompt,
)
from mockllm import MockConfig, MockLLMServer


def run(coro):
    return asyncio.run(coro)


# --- statistics ------------------------------------------------------------


def test_percentile_linear_interpolation_matches_numpy_default():
    v = [4.0, 1.0, 3.0, 2.0]
    assert percentile(v, 0) == 1.0
    assert percentile(v, 100) == 4.0
    assert percentile(v, 50) == 2.5
    assert percentile(v, 90) == pytest.approx(3.7)
    assert percentile([7.0], 99) == 7.0
    assert percentile([], 50) is None
    with pytest.raises(ValueError):
        percentile(v, 101)


def test_poisson_arrivals_are_deterministic_and_have_right_rate():
    a = poisson_arrivals(10.0, 5000, seed=1)
    assert a == poisson_arrivals(10.0, 5000, seed=1)
    assert a == sorted(a)
    gaps = [b - x for x, b in zip([0.0, *a], a, strict=False)]
    assert statistics.mean(gaps) == pytest.approx(0.1, rel=0.05)
    # exponential gaps: stdev == mean
    assert statistics.stdev(gaps) == pytest.approx(0.1, rel=0.08)
    with pytest.raises(ValueError):
        poisson_arrivals(0, 1)


# --- wire protocol ---------------------------------------------------------


def test_sse_parser_handles_arbitrary_byte_boundaries_and_crlf():
    raw = (
        b": keep-alive comment\r\n\r\n"
        b'data: {"a": 1}\r\n\r\n'
        b"event: x\ndata: line1\ndata: line2\n\n"
        b"data:[DONE]\n\n"
    )
    whole = list(SSEParser().feed(raw))
    p = SSEParser()
    bytewise = [e for i in range(len(raw)) for e in p.feed(raw[i : i + 1])]
    assert whole == bytewise == ['{"a": 1}', "line1\nline2", "[DONE]"]


def test_content_of_ignores_role_only_and_usage_chunks():
    assert content_of({"choices": [{"delta": {"role": "assistant", "content": ""}}]}) == ""
    assert content_of({"choices": [{"delta": {"role": "assistant"}}]}) == ""
    assert content_of({"choices": [], "usage": {"completion_tokens": 3}}) == ""
    assert content_of({"choices": [{"delta": {"content": "hi"}}]}) == "hi"
    assert content_of({"choices": [{"text": "hi"}]}) == "hi"


def _reader(data: bytes) -> asyncio.StreamReader:
    r = asyncio.StreamReader()
    r.feed_data(data)
    r.feed_eof()
    return r


async def _collect(raw: bytes, headers):
    reader = _reader(raw)  # StreamReader must be built inside the running loop
    return b"".join([c async for c in iter_body(reader, headers)])


def test_iter_body_chunked_with_extensions_and_trailers():
    raw = b"5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\nX-Trailer: y\r\n\r\n"
    out = run(_collect(raw, {"transfer-encoding": "chunked"}))
    assert out == b"hello world"


def test_iter_body_content_length_and_eof():
    assert run(_collect(b"abcdef", {"content-length": "4"})) == b"abcd"
    assert run(_collect(b"until-eof", {})) == b"until-eof"
    with pytest.raises(asyncio.IncompleteReadError):  # truncated chunk
        run(_collect(b"5\r\nhel", {"transfer-encoding": "chunked"}))
    with pytest.raises(ConnectionError):  # stream ends before the terminating chunk
        run(_collect(b"5\r\nhello\r\n", {"transfer-encoding": "chunked"}))
    with pytest.raises(ConnectionError):
        run(_collect(b"ab", {"content-length": "4"}))


def test_build_payload_chat_vs_completions():
    chat = build_payload(Endpoint("http://h/v1/chat/completions", "m"), "hi", 8)
    assert chat["messages"] == [{"role": "user", "content": "hi"}] and "prompt" not in chat
    assert chat["stream"] and chat["stream_options"] == {"include_usage": True}
    comp = build_payload(Endpoint("http://h/v1/completions", "m"), "hi", 8)
    assert comp["prompt"] == "hi" and "messages" not in comp


def test_synthetic_prompt_is_deterministic_with_requested_length():
    assert synthetic_prompt(50, 3) == synthetic_prompt(50, 3)
    assert len(synthetic_prompt(50, 3).split()) == 50


# --- metrics ---------------------------------------------------------------


def test_tpot_excludes_first_token():
    r = RequestResult(ok=True, scheduled=0, sent=0, ttft=0.2, e2e=1.2, output_tokens=11)
    assert r.tpot == pytest.approx(0.1)
    assert (
        RequestResult(ok=True, scheduled=0, sent=0, ttft=0.2, e2e=0.2, output_tokens=1).tpot is None
    )
    assert RequestResult(ok=False, scheduled=0, sent=0).tpot is None


def test_summarize_goodput_counts_errors_as_slo_misses():
    ok_fast = RequestResult(True, 0, 0, ttft=0.1, e2e=1.0, itls=[0.1], output_tokens=10)
    ok_slow_ttft = RequestResult(True, 0, 0, ttft=0.9, e2e=1.8, itls=[0.1], output_tokens=10)
    ok_slow_tpot = RequestResult(True, 0, 0, ttft=0.1, e2e=3.1, itls=[0.3], output_tokens=11)
    err = RequestResult(False, 0, 0, status=503, error="HTTP 503")
    s = summarize([ok_fast, ok_slow_ttft, ok_slow_tpot, err], 2.0, SLO(ttft=0.5, tpot=0.2))
    assert (s.requests, s.ok, s.errors) == (4, 3, 1)
    assert s.req_per_s == 1.5
    assert s.output_tok_per_s == 31 / 2
    assert s.slo_attainment == 0.25
    assert s.goodput_req_per_s == 0.5
    assert s.ttft["p50"] == pytest.approx(0.1)
    assert s.error_samples == ["HTTP 503"]
    assert "goodput 0.50 req/s" in format_summary(s)


def test_summarize_without_slo_or_results():
    s = summarize([], 1.0)
    assert s.ttft["p50"] is None and s.slo_attainment is None
    assert "ttft" in format_summary(s)


# --- end to end against the mock server ------------------------------------

FAST = dict(step_base_ms=2.0, step_per_seq_ms=0.0, prefill_ms_per_1k=0.0)


def test_streaming_request_end_to_end_uses_usage_and_skips_role_chunk():
    async def go():
        async with MockLLMServer(MockConfig(**FAST)) as srv:
            ep = Endpoint(f"{srv.base_url}/v1/chat/completions", "mock-llm")
            return await send_request(ep, build_payload(ep, "one two three", 12))

    r = run(go())
    assert r.ok and r.status == 200 and r.error is None
    assert r.output_tokens == 12 and r.usage_reported and r.prompt_tokens == 3
    assert len(r.itls) == 11  # role-only chunk didn't count as the first token
    assert 0 < r.ttft < r.e2e and r.tpot > 0


def test_completions_endpoint_streams_text():
    async def go():
        async with MockLLMServer(MockConfig(**FAST)) as srv:
            ep = Endpoint(f"{srv.base_url}/v1/completions", "mock-llm")
            return await send_request(ep, build_payload(ep, "a b", 5))

    r = run(go())
    assert r.ok and r.output_tokens == 5


def test_server_errors_and_refused_connections_are_recorded_not_raised():
    async def go():
        async with MockLLMServer(MockConfig(error_rate=1.0, **FAST)) as srv:
            ep = Endpoint(f"{srv.base_url}/v1/chat/completions", "m")
            res, _ = await run_closed_loop(ep, lambda i: build_payload(ep, "x", 4), 2, 4)
            bad = await send_request(Endpoint(f"{srv.base_url}/nope", "m"), {})
            port = srv.port
        refused = await send_request(Endpoint(f"http://127.0.0.1:{port}/v1/completions", "m"), {})
        return res, bad, refused

    res, bad, refused = run(go())
    assert all(not r.ok and r.status == 503 and "overloaded" in r.error for r in res)
    assert bad.status == 404 and not bad.ok
    assert not refused.ok and refused.status is None and refused.error


def test_timeout_is_enforced():
    async def go():
        async with MockLLMServer(MockConfig(step_base_ms=50.0)) as srv:
            ep = Endpoint(f"{srv.base_url}/v1/chat/completions", "m", timeout=0.1)
            return await send_request(ep, build_payload(ep, "x", 100))

    r = run(go())
    assert not r.ok and "timeout" in r.error


def test_closed_loop_runs_exact_count_and_bounds_concurrency():
    async def go():
        async with MockLLMServer(MockConfig(max_num_seqs=64, **FAST)) as srv:
            ep = Endpoint(f"{srv.base_url}/v1/chat/completions", "m")
            res, dur = await run_closed_loop(ep, lambda i: build_payload(ep, "x", 5), 3, 10)
            return res, dur, srv.max_batch_seen

    res, dur, max_batch = run(go())
    assert len(res) == 10 and all(r.ok for r in res) and dur > 0
    assert max_batch <= 3


def test_queueing_beyond_max_num_seqs_inflates_ttft_not_tpot():
    """With 4 decode slots and 12 users, 8 requests wait a full generation."""
    cfg = MockConfig(max_num_seqs=4, step_base_ms=3.0, step_per_seq_ms=0.0, prefill_ms_per_1k=0.0)

    async def go(conc):
        async with MockLLMServer(cfg) as srv:
            ep = Endpoint(f"{srv.base_url}/v1/chat/completions", "m")
            res, dur = await run_closed_loop(ep, lambda i: build_payload(ep, "x", 20), conc, conc)
            return summarize(res, dur), srv.max_batch_seen

    s4, b4 = run(go(4))
    s12, b12 = run(go(12))
    assert b4 == b12 == 4
    # requests in the last wave wait two full generations (~2 x 20 steps)
    assert s12.ttft["p99"] > 5 * s4.ttft["p99"]
    assert s12.tpot["p50"] == pytest.approx(s4.tpot["p50"], rel=0.5)


def test_bigger_batches_slow_every_token():
    cfg = MockConfig(max_num_seqs=64, step_base_ms=2.0, step_per_seq_ms=2.0, prefill_ms_per_1k=0.0)

    async def go(conc):
        async with MockLLMServer(cfg) as srv:
            ep = Endpoint(f"{srv.base_url}/v1/chat/completions", "m")
            res, dur = await run_closed_loop(ep, lambda i: build_payload(ep, "x", 10), conc, conc)
            return summarize(res, dur)

    one, sixteen = run(go(1)), run(go(16))
    # step 4 ms -> 34 ms: TPOT ideally 8.5x worse, tok/s ideally 16/34 vs 1/4 = 1.88x better.
    # Bounds are loose because CI timers overshoot short sleeps.
    assert sixteen.tpot["p50"] > 3 * one.tpot["p50"]
    assert sixteen.output_tok_per_s > 1.3 * one.output_tok_per_s


def test_open_loop_measures_from_scheduled_time_avoiding_coordinated_omission():
    """One connection, arrivals faster than service: backlog must show up in TTFT."""
    cfg = MockConfig(step_base_ms=5.0, step_per_seq_ms=0.0, prefill_ms_per_1k=0.0)

    async def go():
        async with MockLLMServer(cfg) as srv:
            ep = Endpoint(f"{srv.base_url}/v1/chat/completions", "m")
            return await run_open_loop(
                ep,
                lambda i: build_payload(ep, "x", 10),
                rate=200.0,
                num_requests=8,
                seed=0,
                max_inflight=1,
            )

    res, _ = run(go())
    assert all(r.ok for r in res)
    waits = [r.sent - r.scheduled for r in res]
    assert max(waits) > 0.1  # 8 x ~50 ms services vs ~40 ms of arrivals
    for r in res:
        assert r.ttft >= r.sent - r.scheduled
    # a closed-loop view (timing from `sent`) would hide that backlog entirely
    service_ttft = [r.ttft - (r.sent - r.scheduled) for r in res]
    assert max(service_ttft) < max(r.ttft for r in res) / 2


def test_cli_json_against_mock(capsys):
    rc = main(
        [
            "--mock",
            "--requests",
            "4",
            "--concurrency",
            "2",
            "--max-tokens",
            "4",
            "--prompt-tokens",
            "8",
            "--slo-ttft",
            "5",
            "--json",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["ok"] == 4 and out["slo_attainment"] == 1.0
