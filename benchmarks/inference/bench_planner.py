#!/usr/bin/env python3
# Copyright 2026 The RUAInfer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Streaming TTFT/ITL/throughput benchmark for RUAInfer planner/observer endpoints."""

from __future__ import annotations

import argparse
import ast
import base64
import concurrent.futures
import hashlib
import http.client
import json
import statistics
import time
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np

from ruainfer.client import RUAInferClient
from ruainfer.core.roles import ModelRole

PYTHON_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Execute one Python cell.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    }
]


def _make_png_data_url(seed: int, size: int = 512) -> str:
    import struct
    import zlib

    rng = np.random.default_rng(seed)
    rgb = rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(size))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack("!I", len(data))
            + tag
            + data
            + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack("!IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw, level=1))
        + _chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _ast_digest(code: str | None) -> str | None:
    if not code:
        return None
    try:
        return hashlib.sha256(ast.dump(ast.parse(code)).encode()).hexdigest()[:12]
    except (SyntaxError, TypeError):
        return None


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 4)


def stream_chat_completion(
    base_url: str,
    payload: dict[str, Any],
    *,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Run one streaming SSE ``/v1/chat/completions`` request and measure TTFT/ITL."""
    root = base_url.rstrip("/")
    if not root.endswith("/v1"):
        root = f"{root}/v1"
    parsed = urllib.parse.urlsplit(f"{root}/chat/completions")
    conn_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = conn_cls(
        parsed.hostname or "127.0.0.1",
        parsed.port or (443 if parsed.scheme == "https" else 80),
        timeout=timeout_s,
    )
    body = dict(payload)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    raw = json.dumps(body, separators=(",", ":")).encode("utf-8")

    t_start = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    chunk_times: list[float] = []
    usage: dict[str, Any] = {}
    tool_arg_parts: list[str] = []

    try:
        conn.request(
            "POST",
            parsed.path,
            body=raw,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Connection": "close",
            },
        )
        resp = conn.getresponse()
        if resp.status >= 400:
            err = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status}: {err[:300]}")
        while True:
            line_b = resp.readline()
            if not line_b:
                break
            line = line_b.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            now = time.perf_counter()
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                has_tok = bool(delta.get("content") or delta.get("reasoning_content"))
                for tc in delta.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    if fn.get("arguments"):
                        tool_arg_parts.append(fn["arguments"])
                        has_tok = True
                    elif fn.get("name"):
                        has_tok = True
                if has_tok:
                    if first_tok_t is None:
                        first_tok_t = now
                    else:
                        chunk_times.append(now)
                    last_tok_t = now
    finally:
        conn.close()

    t_end = time.perf_counter()
    e2e_s = t_end - t_start
    ttft_s = (first_tok_t - t_start) if first_tok_t is not None else e2e_s
    decode_s = (
        (last_tok_t - first_tok_t)
        if (first_tok_t is not None and last_tok_t is not None)
        else 0.0
    )
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    decode_tok_s = (
        max(completion_tokens - 1, 1) / decode_s
        if decode_s > 0 and completion_tokens > 0
        else 0.0
    )
    code = None
    if tool_arg_parts:
        try:
            code = json.loads("".join(tool_arg_parts)).get("code")
        except json.JSONDecodeError:
            code = None

    return {
        "e2e_s": round(e2e_s, 4),
        "ttft_s": round(ttft_s, 4),
        "decode_s": round(decode_s, 4),
        "completion_tokens": completion_tokens,
        "decode_tok_s": round(decode_tok_s, 2),
        "ast_digest": _ast_digest(code),
    }


def run_benchmark(
    base_url: str,
    model: str,
    *,
    runs: int = 8,
    warmup: int = 2,
    concurrency: int = 1,
    max_tokens: int = 256,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Run planner streaming benchmark across ``runs`` requests."""
    img0 = _make_png_data_url(17)
    img1 = _make_png_data_url(133)
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Call python once to print the first 20 primes.",
                    },
                    {"type": "image_url", "image_url": {"url": img0}},
                    {"type": "image_url", "image_url": {"url": img1}},
                ],
            }
        ],
        "tools": PYTHON_TOOL_SCHEMA,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    for _ in range(warmup):
        stream_chat_completion(base_url, payload, timeout_s=timeout_s)

    t0 = time.perf_counter()
    if concurrency <= 1:
        records = [
            stream_chat_completion(base_url, payload, timeout_s=timeout_s)
            for _ in range(runs)
        ]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [
                pool.submit(
                    stream_chat_completion, base_url, payload, timeout_s=timeout_s
                )
                for _ in range(runs)
            ]
            records = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    e2e_list = [r["e2e_s"] for r in records]
    ttft_list = [r["ttft_s"] for r in records]
    tok_s_list = [r["decode_tok_s"] for r in records if r["decode_tok_s"] > 0]
    total_out_toks = sum(r["completion_tokens"] for r in records)
    digests = [r["ast_digest"] for r in records if r["ast_digest"]]

    return {
        "base_url": base_url,
        "model": model,
        "runs": runs,
        "concurrency": concurrency,
        "wall_s": round(wall_s, 4),
        "e2e_p50_s": _percentile(e2e_list, 50),
        "e2e_p95_s": _percentile(e2e_list, 95),
        "ttft_p50_s": _percentile(ttft_list, 50),
        "decode_tok_s_mean": round(statistics.mean(tok_s_list), 2)
        if tok_s_list
        else 0.0,
        "aggregate_tok_s": round(total_out_toks / max(wall_s, 1e-6), 2),
        "unique_ast_digests": sorted(set(digests)),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for planner/observer inference benchmarking."""
    ap = argparse.ArgumentParser(description="Benchmark RUAInfer planner/observer.")
    ap.add_argument("--ruainfer-url", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--role", choices=("planner", "observer"), default="planner")
    ap.add_argument("--model", default=None)
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    base_url = args.base_url
    model = args.model
    if args.ruainfer_url:
        role = ModelRole.PLANNER if args.role == "planner" else ModelRole.OBSERVER
        with RUAInferClient.from_url(args.ruainfer_url, timeout_s=args.timeout) as sdk:
            ep = sdk.manifest.require_role(role)
            base_url = base_url or ep.url
            model = model or ep.model_id

    if not base_url:
        ap.error("Provide --ruainfer-url or --base-url")
    model = model or "Qwen/Qwen3.8-27B"

    summary = run_benchmark(
        base_url,
        model,
        runs=args.runs,
        warmup=args.warmup,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
    )
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
