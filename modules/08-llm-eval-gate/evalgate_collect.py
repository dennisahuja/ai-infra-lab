"""Run a golden set against an OpenAI-compatible chat endpoint and record outputs.

Each golden item has a ``task``. The prompts file maps task -> system prompt,
which may contain ``{placeholders}`` filled from the item's ``vars``. Outputs go
to a JSONL file, one record per item, with token usage and latency. The run is
resumable: ids already present in ``--out`` are skipped.

Usage:
  python evalgate_collect.py --golden evalgate_golden.jsonl \
      --prompts evalgate_prompts_v1.json --model qwen3.5:9b \
      --base-url http://localhost:11434/v1 --out runs/baseline.jsonl \
      --extra '{"reasoning_effort": "none"}'
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prompts_digest(prompts: dict[str, str]) -> str:
    """Short content hash of the prompt set, stored with every output record."""
    blob = json.dumps(prompts, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def build_messages(item: dict, prompts: dict[str, str]) -> list[dict]:
    if item["task"] not in prompts:
        raise KeyError(f"prompts file has no system prompt for task {item['task']!r}")
    system = prompts[item["task"]].format(**item.get("vars", {}))
    return [{"role": "system", "content": system}, {"role": "user", "content": item["input"]}]


def chat(
    base_url: str,
    payload: dict,
    api_key: str | None = None,
    timeout: float = 120.0,
    retries: int = 3,
    backoff: float = 1.0,
) -> dict:
    """POST /chat/completions with retries on 429/5xx and connection errors."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode()
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            retryable = e.code == 429 or e.code >= 500
            if not retryable or attempt == retries:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries:
                raise
        time.sleep(backoff * 2**attempt)
    raise AssertionError("unreachable")


def collect(
    golden: list[dict],
    prompts: dict[str, str],
    model: str,
    base_url: str,
    out: Path,
    extra: dict | None = None,
    max_tokens: int = 256,
    api_key: str | None = None,
    retries: int = 3,
    backoff: float = 1.0,
    log=print,
) -> int:
    """Query the endpoint for every item not yet in ``out``. Returns items written."""
    done: set[str] = set()
    if out.exists():
        done = {r["id"] for r in load_jsonl(out)}
    out.parent.mkdir(parents=True, exist_ok=True)
    digest = prompts_digest(prompts)
    written = 0
    with out.open("a") as fh:
        for item in golden:
            if item["id"] in done:
                continue
            payload = {
                "model": model,
                "messages": build_messages(item, prompts),
                "temperature": 0,
                "seed": 0,
                "max_tokens": max_tokens,
                **(extra or {}),
            }
            t0 = time.perf_counter()
            resp = chat(base_url, payload, api_key=api_key, retries=retries, backoff=backoff)
            latency = time.perf_counter() - t0
            usage = resp.get("usage") or {}
            rec = {
                "id": item["id"],
                "output": resp["choices"][0]["message"].get("content") or "",
                "finish_reason": resp["choices"][0].get("finish_reason"),
                "model": model,
                "prompts": digest,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "latency_s": round(latency, 4),
            }
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
            fh.flush()
            written += 1
            if written % 25 == 0:
                log(f"{written} written ({len(done) + written}/{len(golden)})")
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--golden", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra", default="{}", help="JSON merged into each request body")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--api-key-env", default=None, help="env var holding a bearer token")
    a = ap.parse_args(argv)

    api_key = os.environ.get(a.api_key_env) if a.api_key_env else None
    n = collect(
        load_jsonl(a.golden),
        json.loads(a.prompts.read_text()),
        a.model,
        a.base_url,
        a.out,
        extra=json.loads(a.extra),
        max_tokens=a.max_tokens,
        api_key=api_key,
        log=lambda m: print(m, file=sys.stderr),
    )
    print(f"wrote {n} records to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
