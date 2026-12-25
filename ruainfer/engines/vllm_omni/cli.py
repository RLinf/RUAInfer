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

"""Pure-Python CLI and WebSocket path helpers shared by ``vllm_omni`` planners."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

DEFAULT_WS_STREAM_PATH = "/v1/video/chat/stream"
OMNI_RESERVED_ARGS = frozenset(
    {
        "deploy_config",
        "trust_remote_code",
        "allowed_local_media_path",
        "ws_stream_path",
    }
)


def resolve_ws_stream_path(args: Mapping[str, Any] | None) -> str:
    """Return the normalized WebSocket streaming path for a ``vllm_omni`` endpoint."""
    raw = str((args or {}).get("ws_stream_path") or DEFAULT_WS_STREAM_PATH).strip()
    if not raw:
        return DEFAULT_WS_STREAM_PATH
    return raw if raw.startswith("/") else f"/{raw}"


def build_vllm_omni_serve_argv(
    *,
    python: str,
    model: str,
    host: str,
    port: int,
    tp: int,
    dtype: str,
    gpu_memory_utilization: float,
    dp: int = 1,
    max_model_len: int | None = None,
    max_num_seqs: int | None = None,
    max_num_batched_tokens: int | None = None,
    enforce_eager: bool = False,
    default_allowed_local_media_path: str | None = None,
    args: Mapping[str, Any] | None = None,
) -> list[str]:
    """Build the shared ``vllm serve <model> --omni`` subprocess argv."""
    opts = args or {}
    argv: list[str] = [
        python,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        model,
        "--omni",
        "--host",
        host,
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(tp),
        "--dtype",
        dtype,
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
    ]
    if dp > 1:
        argv.extend(["--data-parallel-size", str(dp)])
    if max_model_len is not None:
        argv.extend(["--max-model-len", str(max_model_len)])
    if max_num_seqs is not None:
        argv.extend(["--max-num-seqs", str(max_num_seqs)])
    if max_num_batched_tokens is not None:
        argv.extend(["--max-num-batched-tokens", str(max_num_batched_tokens)])
    if deploy_cfg := opts.get("deploy_config"):
        argv.extend(["--deploy-config", str(deploy_cfg)])
    if opts.get("trust_remote_code", True):
        argv.append("--trust-remote-code")
    if media_path := opts.get(
        "allowed_local_media_path", default_allowed_local_media_path
    ):
        argv.extend(["--allowed-local-media-path", str(media_path)])
    if enforce_eager or opts.get("enforce_eager", False):
        argv.append("--enforce-eager")
    return argv


__all__ = [
    "DEFAULT_WS_STREAM_PATH",
    "OMNI_RESERVED_ARGS",
    "build_vllm_omni_serve_argv",
    "resolve_ws_stream_path",
]
