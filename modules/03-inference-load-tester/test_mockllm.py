import asyncio
import json

from mockllm import MockConfig, MockLLMServer, count_prompt_tokens


async def _http(port: int, raw: bytes) -> tuple[bytes, bytes]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(raw)
    await writer.drain()
    data = await reader.read()
    writer.close()
    head, _, body = data.partition(b"\r\n\r\n")
    return head, body


def _post(path: str, body: dict) -> bytes:
    data = json.dumps(body).encode()
    return f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data


FAST = MockConfig(step_base_ms=1.0, step_per_seq_ms=0.0, prefill_ms_per_1k=0.0)


def test_count_prompt_tokens():
    assert count_prompt_tokens({"messages": [{"content": "a b"}, {"content": "c"}]}) == 3
    assert count_prompt_tokens({"prompt": ["a b", "c d"]}) == 4
    assert count_prompt_tokens({"prompt": ""}) == 1


def test_non_streaming_chat_returns_usage():
    async def go():
        async with MockLLMServer(FAST) as srv:
            return await _http(
                srv.port,
                _post(
                    "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "hi there"}], "max_tokens": 3},
                ),
            )

    head, body = asyncio.run(go())
    assert head.startswith(b"HTTP/1.1 200")
    obj = json.loads(body)
    assert obj["usage"] == {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
    assert obj["choices"][0]["message"]["content"] == "tok tok tok "


def test_streaming_is_chunked_sse_with_role_chunk_usage_and_done():
    async def go():
        async with MockLLMServer(FAST) as srv:
            return await _http(
                srv.port,
                _post(
                    "/v1/chat/completions",
                    {
                        "messages": [{"content": "x"}],
                        "max_completion_tokens": 2,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                ),
            )

    head, body = asyncio.run(go())
    assert b"Transfer-Encoding: chunked" in head and b"text/event-stream" in head
    assert body.endswith(b"0\r\n\r\n")
    events = [ln[6:] for ln in body.split(b"\n") if ln.startswith(b"data: ")]
    assert events[-1] == b"[DONE]"
    parsed = [json.loads(e) for e in events[:-1]]
    assert parsed[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert [p["choices"][0]["delta"].get("content") for p in parsed[1:3]] == ["tok ", "tok "]
    assert parsed[3]["choices"][0]["finish_reason"] == "length"
    assert parsed[4]["usage"]["completion_tokens"] == 2


def test_models_404_and_bad_json():
    async def go():
        async with MockLLMServer(FAST) as srv:
            models = await _http(srv.port, b"GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n")
            missing = await _http(srv.port, _post("/v2/x", {}))
            bad = await _http(
                srv.port,
                b"POST /v1/completions HTTP/1.1\r\nContent-Length: 3\r\n\r\n{{{",
            )
            return models, missing, bad

    models, missing, bad = asyncio.run(go())
    assert json.loads(models[1])["data"][0]["id"] == "mock-llm"
    assert missing[0].startswith(b"HTTP/1.1 404")
    assert bad[0].startswith(b"HTTP/1.1 400")


def test_client_disconnect_frees_the_batch_slot():
    cfg = MockConfig(max_num_seqs=1, step_base_ms=2.0, step_per_seq_ms=0.0, prefill_ms_per_1k=0)

    async def go():
        async with MockLLMServer(cfg) as srv:
            r, w = await asyncio.open_connection("127.0.0.1", srv.port)
            w.write(_post("/v1/completions", {"prompt": "x", "max_tokens": 10_000, "stream": True}))
            await w.drain()
            await r.readline()  # stream started, slot is taken
            w.close()
            # the only slot must be released so this request can finish quickly
            return await asyncio.wait_for(
                _http(srv.port, _post("/v1/completions", {"prompt": "x", "max_tokens": 2})), 2.0
            )

    head, body = asyncio.run(go())
    assert head.startswith(b"HTTP/1.1 200")
    assert json.loads(body)["usage"]["completion_tokens"] == 2
