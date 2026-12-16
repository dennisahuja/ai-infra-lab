#!/usr/bin/env python3
"""A tiny OpenAI-compatible streaming server that behaves like a GPU under load.

It is not a model. It exists so the load tester has a target whose latency
depends on load in the same way a continuous-batching engine (vLLM, TGI,
SGLang) does:

* At most ``max_num_seqs`` sequences decode at once (vLLM's ``--max-num-seqs``).
  Everything else waits in a FIFO queue, so time to first token (TTFT) grows
  once the batch is full.
* Every engine step emits one token to every running sequence. A step costs
  ``step_base_ms + step_per_seq_ms * batch_size``, plus prefill time for the
  sequences admitted in that step. Bigger batches mean more tokens/s overall
  but a slower time per output token (TPOT) for each request.

Endpoints: ``POST /v1/chat/completions``, ``POST /v1/completions`` (both with
``stream`` true or false and ``stream_options.include_usage``) and
``GET /v1/models``. Streaming uses SSE over chunked transfer encoding, with a
role-only first chunk, as OpenAI and vLLM do.

Run standalone: ``python mockllm.py --port 8000 --max-num-seqs 16``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import random
import time
from collections import deque
from dataclasses import dataclass, field

MODEL_NAME = "mock-llm"


@dataclass
class MockConfig:
    max_num_seqs: int = 16
    step_base_ms: float = 8.0
    step_per_seq_ms: float = 0.5
    prefill_ms_per_1k: float = 20.0
    default_max_tokens: int = 128
    error_rate: float = 0.0  # fraction of requests answered with 503
    seed: int = 0


@dataclass
class _Seq:
    prompt_tokens: int
    remaining: int
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    cancelled: bool = False


def count_prompt_tokens(body: dict) -> int:
    """Whitespace word count as a stand-in for a tokenizer (>= 1)."""
    if "messages" in body:
        text = " ".join(str(m.get("content", "")) for m in body["messages"])
    else:
        prompt = body.get("prompt", "")
        text = " ".join(prompt) if isinstance(prompt, list) else str(prompt)
    return max(1, len(text.split()))


def _chunk(data: bytes) -> bytes:
    return f"{len(data):x}\r\n".encode() + data + b"\r\n"


def _sse(obj: dict | str) -> bytes:
    payload = obj if isinstance(obj, str) else json.dumps(obj, separators=(",", ":"))
    return _chunk(f"data: {payload}\n\n".encode())


class MockLLMServer:
    def __init__(self, config: MockConfig | None = None, host: str = "127.0.0.1", port: int = 0):
        self.config = config or MockConfig()
        self.host = host
        self._port = port
        self._server: asyncio.Server | None = None
        self._sched: asyncio.Task | None = None
        self._waiting: deque[_Seq] = deque()
        self._running: list[_Seq] = []
        self._wake = asyncio.Event()
        self._handlers: set[asyncio.Task] = set()
        self._rng = random.Random(self.config.seed)
        self.max_batch_seen = 0
        self.steps = 0

    @property
    def port(self) -> int:
        assert self._server is not None, "server not started"
        return self._server.sockets[0].getsockname()[1]

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    async def start(self) -> MockLLMServer:
        self._server = await asyncio.start_server(self._handle, self.host, self._port)
        self._sched = asyncio.create_task(self._scheduler())
        return self

    async def close(self) -> None:
        if self._sched:
            self._sched.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._sched
        if self._server:
            self._server.close()
            # handlers blocked on a token queue would otherwise keep wait_closed() hanging
            for task in list(self._handlers):
                task.cancel()
            await asyncio.gather(*self._handlers, return_exceptions=True)
            await self._server.wait_closed()

    async def __aenter__(self) -> MockLLMServer:
        return await self.start()

    async def __aexit__(self, *exc) -> None:
        await self.close()

    # ---- engine -------------------------------------------------------------
    async def _scheduler(self) -> None:
        cfg = self.config
        while True:
            if not self._waiting and not self._running:
                self._wake.clear()
                await self._wake.wait()
                continue
            admitted = []
            while self._waiting and len(self._running) < cfg.max_num_seqs:
                seq = self._waiting.popleft()
                if not seq.cancelled:
                    self._running.append(seq)
                    admitted.append(seq)
            if not self._running:
                continue
            batch = len(self._running)
            self.max_batch_seen = max(self.max_batch_seen, batch)
            prefill_ms = sum(s.prompt_tokens for s in admitted) / 1000 * cfg.prefill_ms_per_1k
            await asyncio.sleep((cfg.step_base_ms + cfg.step_per_seq_ms * batch + prefill_ms) / 1e3)
            self.steps += 1
            still = []
            for seq in self._running:
                if seq.cancelled:
                    continue
                seq.queue.put_nowait(1)
                seq.remaining -= 1
                if seq.remaining > 0:
                    still.append(seq)
                else:
                    seq.queue.put_nowait(None)
            self._running = still

    def _submit(self, prompt_tokens: int, max_tokens: int) -> _Seq:
        seq = _Seq(prompt_tokens=prompt_tokens, remaining=max_tokens)
        self._waiting.append(seq)
        self._wake.set()
        return seq

    # ---- HTTP ---------------------------------------------------------------
    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        seq: _Seq | None = None
        task = asyncio.current_task()
        if task is not None:
            self._handlers.add(task)
        try:
            request_line = (await reader.readline()).decode("latin-1").strip()
            if not request_line:
                return
            method, path, _ = request_line.split(" ", 2)
            headers = {}
            while (line := await reader.readline()) not in (b"\r\n", b"\n", b""):
                k, _, v = line.decode("latin-1").partition(":")
                headers[k.strip().lower()] = v.strip()
            body_raw = await reader.readexactly(int(headers.get("content-length", "0")))

            if method == "GET" and path == "/v1/models":
                await self._json(writer, 200, {"object": "list", "data": [{"id": MODEL_NAME}]})
                return
            chat = path == "/v1/chat/completions"
            if method != "POST" or path not in ("/v1/chat/completions", "/v1/completions"):
                await self._json(writer, 404, {"error": {"message": f"no route {path}"}})
                return
            try:
                body = json.loads(body_raw or b"{}")
            except json.JSONDecodeError:
                await self._json(writer, 400, {"error": {"message": "invalid JSON"}})
                return
            if self.config.error_rate and self._rng.random() < self.config.error_rate:
                await self._json(writer, 503, {"error": {"message": "overloaded"}})
                return

            prompt_tokens = count_prompt_tokens(body)
            max_tokens = int(
                body.get("max_completion_tokens")
                or body.get("max_tokens")
                or self.config.default_max_tokens
            )
            seq = self._submit(prompt_tokens, max(1, max_tokens))
            if body.get("stream"):
                include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
                await self._stream(writer, seq, chat, prompt_tokens, include_usage)
            else:
                n = 0
                while await seq.queue.get() is not None:
                    n += 1
                text = "tok " * n
                choice = (
                    {"index": 0, "message": {"role": "assistant", "content": text}}
                    if chat
                    else {"index": 0, "text": text}
                )
                choice["finish_reason"] = "length"
                await self._json(
                    writer,
                    200,
                    {
                        "id": "cmpl-mock",
                        "object": "chat.completion" if chat else "text_completion",
                        "model": MODEL_NAME,
                        "choices": [choice],
                        "usage": _usage(prompt_tokens, n),
                    },
                )
        except (ConnectionError, asyncio.IncompleteReadError, ValueError):
            pass
        finally:
            if seq is not None:
                seq.cancelled = True
            self._handlers.discard(task)
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def _stream(self, writer, seq: _Seq, chat: bool, prompt_tokens: int, usage: bool):
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            b"Cache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
        )
        obj = "chat.completion.chunk" if chat else "text_completion"
        created = int(time.time())

        def frame(delta: dict | None = None, finish: str | None = None) -> dict:
            choice: dict = {"index": 0, "finish_reason": finish}
            if chat:
                choice["delta"] = delta or {}
            else:
                choice["text"] = (delta or {}).get("content", "")
            return {
                "id": "cmpl-mock",
                "object": obj,
                "created": created,
                "model": MODEL_NAME,
                "choices": [choice],
            }

        if chat:  # role-only first chunk carries no content, like OpenAI/vLLM
            writer.write(_sse(frame({"role": "assistant", "content": ""})))
            await writer.drain()
        n = 0
        while await seq.queue.get() is not None:
            n += 1
            writer.write(_sse(frame({"content": "tok "})))
            await writer.drain()
        writer.write(_sse(frame(finish="length")))
        if usage:
            writer.write(
                _sse(
                    {
                        "id": "cmpl-mock",
                        "object": obj,
                        "created": created,
                        "model": MODEL_NAME,
                        "choices": [],
                        "usage": _usage(prompt_tokens, n),
                    }
                )
            )
        writer.write(_sse("[DONE]") + b"0\r\n\r\n")
        await writer.drain()

    @staticmethod
    async def _json(writer: asyncio.StreamWriter, status: int, obj: dict) -> None:
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 503: "Service Unavailable"}
        data = json.dumps(obj).encode()
        writer.write(
            f"HTTP/1.1 {status} {reason.get(status, '')}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n".encode()
            + data
        )
        await writer.drain()


def _usage(prompt: int, completion: int) -> dict:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--step-base-ms", type=float, default=8.0)
    ap.add_argument("--step-per-seq-ms", type=float, default=0.5)
    ap.add_argument("--prefill-ms-per-1k", type=float, default=20.0)
    args = ap.parse_args()
    cfg = MockConfig(
        max_num_seqs=args.max_num_seqs,
        step_base_ms=args.step_base_ms,
        step_per_seq_ms=args.step_per_seq_ms,
        prefill_ms_per_1k=args.prefill_ms_per_1k,
    )

    async def serve() -> None:
        async with MockLLMServer(cfg, args.host, args.port) as srv:
            print(f"mock LLM on {srv.base_url}/v1  (max_num_seqs={cfg.max_num_seqs})")
            await asyncio.Event().wait()

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(serve())


if __name__ == "__main__":
    main()
