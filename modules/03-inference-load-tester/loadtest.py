#!/usr/bin/env python3
"""Load-test an OpenAI-compatible streaming endpoint: TTFT, TPOT, ITL, goodput.

Standard library only (asyncio sockets, a hand-rolled HTTP/1.1 client with
chunked decoding, and an incremental SSE parser), so the numbers aren't
distorted by a client library's buffering.

Two load models:

* **closed loop** (``--concurrency N``): N virtual users, each sends its next
  request as soon as the previous one finishes. This is good for finding
  capacity, but the offered load drops as the server slows down.
* **open loop** (``--rate R``): Poisson arrivals at R req/s no matter how the
  server is doing. Latency is measured from the *scheduled* arrival time, so a
  client-side backlog counts against the server instead of being hidden
  (coordinated omission).

Examples::

    python loadtest.py --url http://localhost:8000/v1/chat/completions \\
        --model meta-llama/Llama-3.1-8B-Instruct --concurrency 16 --requests 200
    python loadtest.py --mock --sweep 1,4,16,32,64 --slo-ttft 0.5 --slo-tpot 0.05
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import ssl
import sys
import time
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import asdict, dataclass, field
from urllib.parse import urlsplit

Clock = Callable[[], float]

# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (same as numpy's default); None if empty."""
    if not values:
        return None
    if not 0 <= q <= 100:
        raise ValueError("q must be in [0, 100]")
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


# ---------------------------------------------------------------------------
# wire protocol: HTTP/1.1 body framing + server-sent events
# ---------------------------------------------------------------------------


async def iter_body(reader: asyncio.StreamReader, headers: dict[str, str]) -> AsyncIterator[bytes]:
    """Yield raw body bytes, undoing chunked transfer encoding if present."""
    if "chunked" in headers.get("transfer-encoding", "").lower():
        while True:
            size_line = await reader.readline()
            if not size_line:
                raise ConnectionError("connection closed inside chunked body")
            size = int(size_line.split(b";", 1)[0].strip() or b"0", 16)
            if size == 0:
                while (await reader.readline()) not in (b"\r\n", b"\n", b""):
                    pass  # trailers
                return
            yield await reader.readexactly(size)
            await reader.readexactly(2)  # CRLF after each chunk
    elif "content-length" in headers:
        remaining = int(headers["content-length"])
        while remaining > 0:
            data = await reader.read(min(remaining, 65536))
            if not data:
                raise ConnectionError("connection closed before content-length was read")
            remaining -= len(data)
            yield data
    else:
        while data := await reader.read(65536):
            yield data


class SSEParser:
    """Incremental server-sent-events parser that yields each event's ``data``.

    Handles arbitrary byte boundaries, CRLF or LF line endings and multi-line
    ``data:`` fields. Comments (``:``) and other fields are ignored.
    """

    def __init__(self) -> None:
        self._buf = b""
        self._data: list[str] = []

    def feed(self, chunk: bytes) -> Iterator[str]:
        self._buf += chunk
        while True:
            nl = self._buf.find(b"\n")
            if nl < 0:
                return
            line, self._buf = self._buf[:nl].rstrip(b"\r"), self._buf[nl + 1 :]
            if not line:
                if self._data:
                    yield "\n".join(self._data)
                    self._data = []
            elif line.startswith(b"data:"):
                value = line[5:]
                self._data.append((value[1:] if value.startswith(b" ") else value).decode())


def content_of(event: dict) -> str:
    """Generated text in one streamed chunk (chat ``delta.content`` or ``text``)."""
    choices = event.get("choices") or []
    if not choices:
        return ""
    c = choices[0]
    return (c.get("delta") or {}).get("content") or c.get("text") or ""


# ---------------------------------------------------------------------------
# one request
# ---------------------------------------------------------------------------


@dataclass
class RequestResult:
    ok: bool
    scheduled: float  # when the request *should* have been sent (open loop)
    sent: float  # when it actually was sent
    ttft: float | None = None  # first content token - scheduled
    e2e: float | None = None  # last byte - scheduled
    itls: list[float] = field(default_factory=list)  # gaps between content chunks
    output_tokens: int = 0
    prompt_tokens: int | None = None
    usage_reported: bool = False
    status: int | None = None
    error: str | None = None

    @property
    def tpot(self) -> float | None:
        """Mean time per output token after the first: (e2e - ttft) / (n - 1)."""
        if not self.ok or self.ttft is None or self.e2e is None or self.output_tokens < 2:
            return None
        return (self.e2e - self.ttft) / (self.output_tokens - 1)


@dataclass
class Endpoint:
    url: str
    model: str
    api_key: str | None = None
    timeout: float = 300.0

    @property
    def is_chat(self) -> bool:
        return urlsplit(self.url).path.rstrip("/").endswith("/chat/completions")


def build_payload(ep: Endpoint, prompt: str, max_tokens: int) -> dict:
    body: dict = {
        "model": ep.model,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0,
    }
    if ep.is_chat:
        body["messages"] = [{"role": "user", "content": prompt}]
    else:
        body["prompt"] = prompt
    return body


async def send_request(
    ep: Endpoint,
    payload: dict,
    scheduled: float | None = None,
    clock: Clock = time.perf_counter,
) -> RequestResult:
    """Send one streaming request and time it. Never raises for server errors."""
    sent = clock()
    res = RequestResult(ok=False, scheduled=sent if scheduled is None else scheduled, sent=sent)
    u = urlsplit(ep.url)
    https = u.scheme == "https"
    port = u.port or (443 if https else 80)
    path = (u.path or "/") + (f"?{u.query}" if u.query else "")
    body = json.dumps(payload).encode()
    head = [
        f"POST {path} HTTP/1.1",
        f"Host: {u.hostname}" + (f":{u.port}" if u.port else ""),
        "Content-Type: application/json",
        "Accept: text/event-stream",
        f"Content-Length: {len(body)}",
        "Connection: close",
    ]
    if ep.api_key:
        head.append(f"Authorization: Bearer {ep.api_key}")
    writer = None
    try:
        async with asyncio.timeout(ep.timeout):
            reader, writer = await asyncio.open_connection(
                u.hostname, port, ssl=ssl.create_default_context() if https else None
            )
            writer.write(("\r\n".join(head) + "\r\n\r\n").encode() + body)
            await writer.drain()

            status_line = await reader.readline()
            if not status_line:
                raise ConnectionError("empty response")
            res.status = int(status_line.split()[1])
            headers: dict[str, str] = {}
            while (line := await reader.readline()) not in (b"\r\n", b"\n", b""):
                k, _, v = line.decode("latin-1").partition(":")
                headers[k.strip().lower()] = v.strip()

            if res.status != 200:
                raw = b"".join([c async for c in iter_body(reader, headers)])
                res.error = f"HTTP {res.status}: {raw[:200].decode(errors='replace')}"
                return res

            parser, last, done = SSEParser(), None, False
            async for chunk in iter_body(reader, headers):
                for data in parser.feed(chunk):
                    if data.strip() == "[DONE]":
                        done = True
                        break
                    event = json.loads(data)
                    if "error" in event:
                        raise RuntimeError(f"stream error: {event['error']}")
                    if content_of(event):
                        now = clock()
                        if last is None:
                            res.ttft = now - res.scheduled
                        else:
                            res.itls.append(now - last)
                        last = now
                        res.output_tokens += 1
                    if usage := event.get("usage"):
                        res.prompt_tokens = usage.get("prompt_tokens")
                        res.output_tokens = usage.get("completion_tokens", res.output_tokens)
                        res.usage_reported = True
                if done:
                    break
            res.e2e = clock() - res.scheduled
            if res.ttft is None:
                res.error = "stream finished without any content"
            else:
                res.ok = True
    except TimeoutError:
        res.error = f"timeout after {ep.timeout}s"
    except (OSError, ConnectionError, asyncio.IncompleteReadError, ValueError, RuntimeError) as e:
        res.error = f"{type(e).__name__}: {e}"
    finally:
        if writer is not None:
            writer.close()
    return res


# ---------------------------------------------------------------------------
# load models
# ---------------------------------------------------------------------------


async def run_closed_loop(
    ep: Endpoint,
    make_payload: Callable[[int], dict],
    concurrency: int,
    num_requests: int,
    clock: Clock = time.perf_counter,
) -> tuple[list[RequestResult], float]:
    """N workers issue requests back to back until ``num_requests`` are done."""
    if concurrency < 1 or num_requests < 1:
        raise ValueError("concurrency and num_requests must be >= 1")
    results: list[RequestResult] = []
    counter = iter(range(num_requests))

    async def worker() -> None:
        for i in counter:  # shared iterator: each index is taken exactly once
            results.append(await send_request(ep, make_payload(i), clock=clock))

    t0 = clock()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return results, clock() - t0


def poisson_arrivals(rate: float, n: int, seed: int = 0) -> list[float]:
    """Arrival offsets (s) of a Poisson process: exponential gaps with mean 1/rate."""
    if rate <= 0:
        raise ValueError("rate must be > 0")
    rng, t, out = random.Random(seed), 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        out.append(t)
    return out


async def run_open_loop(
    ep: Endpoint,
    make_payload: Callable[[int], dict],
    rate: float,
    num_requests: int,
    seed: int = 0,
    max_inflight: int | None = None,
    clock: Clock = time.perf_counter,
) -> tuple[list[RequestResult], float]:
    """Poisson arrivals at ``rate`` req/s, timed from each *scheduled* arrival.

    ``max_inflight`` caps client connections. Time spent waiting for a slot
    still counts toward latency, which is the point.
    """
    sem = asyncio.Semaphore(max_inflight) if max_inflight else None
    t0 = clock()

    async def one(i: int, at: float) -> RequestResult:
        if sem is None:
            return await send_request(ep, make_payload(i), scheduled=at, clock=clock)
        async with sem:
            return await send_request(ep, make_payload(i), scheduled=at, clock=clock)

    tasks = []
    for i, offset in enumerate(poisson_arrivals(rate, num_requests, seed)):
        delay = t0 + offset - clock()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(one(i, t0 + offset)))
    results = list(await asyncio.gather(*tasks))
    return results, clock() - t0


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------


@dataclass
class SLO:
    ttft: float | None = None  # seconds
    tpot: float | None = None  # seconds

    def met(self, r: RequestResult) -> bool:
        if not r.ok:
            return False
        if self.ttft is not None and (r.ttft is None or r.ttft > self.ttft):
            return False
        return not (self.tpot is not None and r.tpot is not None and r.tpot > self.tpot)


@dataclass
class Summary:
    requests: int
    ok: int
    errors: int
    duration_s: float
    req_per_s: float
    output_tok_per_s: float
    ttft: dict[str, float | None]
    tpot: dict[str, float | None]
    itl: dict[str, float | None]
    e2e: dict[str, float | None]
    slo_attainment: float | None = None
    goodput_req_per_s: float | None = None
    error_samples: list[str] = field(default_factory=list)


def _pcts(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": sum(values) / len(values) if values else None,
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p99": percentile(values, 99),
    }


def summarize(results: list[RequestResult], duration: float, slo: SLO | None = None) -> Summary:
    ok = [r for r in results if r.ok]
    dur = max(duration, 1e-9)
    s = Summary(
        requests=len(results),
        ok=len(ok),
        errors=len(results) - len(ok),
        duration_s=duration,
        req_per_s=len(ok) / dur,
        output_tok_per_s=sum(r.output_tokens for r in ok) / dur,
        ttft=_pcts([r.ttft for r in ok if r.ttft is not None]),
        tpot=_pcts([r.tpot for r in ok if r.tpot is not None]),
        itl=_pcts([x for r in ok for x in r.itls]),
        e2e=_pcts([r.e2e for r in ok if r.e2e is not None]),
        error_samples=sorted({r.error for r in results if r.error})[:5],
    )
    if slo is not None and results:
        good = sum(slo.met(r) for r in results)
        s.slo_attainment = good / len(results)
        s.goodput_req_per_s = good / dur
    return s


def _ms(v: float | None) -> str:
    return "-" if v is None else f"{v * 1e3:.1f}"


def format_summary(s: Summary) -> str:
    lines = [
        f"requests {s.requests}  ok {s.ok}  errors {s.errors}  duration {s.duration_s:.2f}s",
        f"throughput {s.req_per_s:.2f} req/s  {s.output_tok_per_s:,.0f} output tok/s",
        f"{'(ms)':<6}{'mean':>9}{'p50':>9}{'p90':>9}{'p99':>9}",
    ]
    for name in ("ttft", "tpot", "itl", "e2e"):
        d = getattr(s, name)
        lines.append(
            f"{name:<6}" + "".join(f"{_ms(d[k]):>9}" for k in ("mean", "p50", "p90", "p99"))
        )
    if s.slo_attainment is not None:
        lines.append(
            f"SLO attainment {s.slo_attainment:.1%}  goodput {s.goodput_req_per_s:.2f} req/s"
        )
    lines += [f"error: {e}" for e in s.error_samples]
    return "\n".join(lines)


SWEEP_HEADER = (
    f"{'load':>6} {'req/s':>7} {'tok/s':>7} {'ttft p50':>9} {'ttft p99':>9} "
    f"{'tpot p50':>9} {'tpot p99':>9} {'slo%':>6} {'goodput':>8}"
)


def format_sweep_row(load: str, s: Summary) -> str:
    slo = "-" if s.slo_attainment is None else f"{s.slo_attainment:.0%}"
    good = "-" if s.goodput_req_per_s is None else f"{s.goodput_req_per_s:.2f}"
    return (
        f"{load:>6} {s.req_per_s:>7.2f} {s.output_tok_per_s:>7,.0f} {_ms(s.ttft['p50']):>9} "
        f"{_ms(s.ttft['p99']):>9} {_ms(s.tpot['p50']):>9} {_ms(s.tpot['p99']):>9} "
        f"{slo:>6} {good:>8}"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_WORDS = (
    "the", "quick", "brown", "fox", "jumps", "over", "a", "lazy", "dog", "while",
    "engineers", "measure", "latency", "throughput", "queueing", "batching",
    "memory", "tokens", "cache", "prefill", "decode", "scheduler",
)  # fmt: skip


def synthetic_prompt(n_words: int, seed: int) -> str:
    """Deterministic prompt of ``n_words`` words (roughly n tokens for most tokenizers)."""
    rng = random.Random(seed)
    return " ".join(rng.choice(_WORDS) for _ in range(n_words))


async def _main(args: argparse.Namespace) -> int:
    server = None
    url = args.url
    if args.mock:
        from mockllm import MockConfig, MockLLMServer

        server = await MockLLMServer(MockConfig(max_num_seqs=args.mock_max_num_seqs)).start()
        url = f"{server.base_url}/v1/chat/completions"
    if not url:
        print("error: --url or --mock is required", file=sys.stderr)
        return 2
    ep = Endpoint(
        url=url,
        model=args.model,
        api_key=os.environ.get(args.api_key_env) if args.api_key_env else None,
        timeout=args.timeout,
    )
    slo = SLO(args.slo_ttft, args.slo_tpot) if (args.slo_ttft or args.slo_tpot) else None

    def make_payload(i: int) -> dict:
        return build_payload(ep, synthetic_prompt(args.prompt_tokens, i), args.max_tokens)

    async def run(load: float) -> Summary:
        if args.rate or args.sweep_mode == "rate":
            res, dur = await run_open_loop(
                ep, make_payload, load, args.requests, args.seed, args.max_inflight
            )
        else:
            res, dur = await run_closed_loop(ep, make_payload, int(load), args.requests)
        return summarize(res, dur, slo)

    try:
        if args.sweep:
            print(f"# {args.sweep_mode} sweep, {args.requests} requests per point")
            print(SWEEP_HEADER)
            out = []
            for load in (float(x) for x in args.sweep.split(",")):
                s = await run(load)
                out.append({"load": load, **asdict(s)})
                print(format_sweep_row(f"{load:g}", s), flush=True)
            if args.json:
                print(json.dumps(out, indent=2))
        else:
            s = await run(args.rate or args.concurrency)
            print(json.dumps(asdict(s), indent=2) if args.json else format_summary(s))
            return 0 if s.ok else 1
    finally:
        if server:
            await server.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", help="e.g. http://localhost:8000/v1/chat/completions")
    ap.add_argument("--model", default="mock-llm")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var holding the key")
    ap.add_argument("--mock", action="store_true", help="start the in-process mock server")
    ap.add_argument("--mock-max-num-seqs", type=int, default=16)
    load = ap.add_mutually_exclusive_group()
    load.add_argument("--concurrency", type=int, default=8, help="closed loop users")
    load.add_argument("--rate", type=float, help="open loop Poisson arrival rate (req/s)")
    ap.add_argument("--sweep", help="comma-separated loads, e.g. 1,4,16,64")
    ap.add_argument("--sweep-mode", choices=["concurrency", "rate"], default="concurrency")
    ap.add_argument("--requests", type=int, default=100)
    ap.add_argument("--prompt-tokens", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--max-inflight", type=int, help="open loop connection cap")
    ap.add_argument("--slo-ttft", type=float, help="seconds")
    ap.add_argument("--slo-tpot", type=float, help="seconds")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    return asyncio.run(_main(ap.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
