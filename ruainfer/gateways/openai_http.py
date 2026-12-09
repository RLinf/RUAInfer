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

"""OpenAI-compatible HTTP gateway for ``planner`` and ``observer`` roles."""

from __future__ import annotations

import http.client
import json
import os
import socket
import socketserver
import threading
import time
import urllib.parse
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import httpx

from ruainfer.core.errors import ConfigError
from ruainfer.core.roles import OPENAI_HTTP_ROLES, RoleProtocol
from ruainfer.gateways.base import RoleGateway
from ruainfer.models.base import ModelAdapter
from ruainfer.session.control import SessionControlManager
from ruainfer.session.observation_store import ObservationStore, parse_frame_uri_options

CompletionHandler = Callable[[dict[str, Any]], dict[str, Any]]


def _normalize_spec_sampling_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize unsupported sampling defaults while preserving client temperature/top_p."""
    if payload.get("logprobs") is not None or payload.get("top_logprobs") is not None:
        return payload
    out = dict(payload)
    out.setdefault("top_k", -1)
    out.setdefault("min_p", 0.0)
    out.setdefault("presence_penalty", 0.0)
    out.setdefault("frequency_penalty", 0.0)
    out.setdefault("repetition_penalty", 1.0)
    return out


class _GatewayTelemetry:
    """Thread-safe counter store for OpenAI HTTP proxy traffic and evictions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests_total = 0
        self.requests_failed = 0
        self.evictions_total = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0
        self.total_latency_ms = 0.0
        self.recent_evictions: list[dict[str, Any]] = []

    def record_request(
        self, response: dict[str, Any] | None, latency_ms: float
    ) -> None:
        usage = (response or {}).get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        with self._lock:
            self.requests_total += 1
            self.total_latency_ms += latency_ms
            self.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
            self.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
            self.cached_tokens += int(details.get("cached_tokens", 0) or 0)

    def record_failure(self, latency_ms: float) -> None:
        with self._lock:
            self.requests_total += 1
            self.requests_failed += 1
            self.total_latency_ms += latency_ms

    def record_eviction(self, event: dict[str, Any]) -> None:
        with self._lock:
            self.evictions_total += 1
            self.recent_evictions.append(event)
            if len(self.recent_evictions) > 64:
                self.recent_evictions = self.recent_evictions[-64:]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            mean_ms = (
                self.total_latency_ms / self.requests_total
                if self.requests_total
                else 0.0
            )
            return {
                "requests_total": self.requests_total,
                "requests_failed": self.requests_failed,
                "evictions_total": self.evictions_total,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cached_tokens": self.cached_tokens,
                "mean_latency_ms": mean_ms,
            }


class _OpenAIHttpHandler(BaseHTTPRequestHandler):
    """HTTP handler serving OpenAI APIs, ``/health``, and ``/v1/ruainfer/evict``."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def address_string(self) -> str:
        if isinstance(self.client_address, str) or not self.client_address:
            return "unix"
        return str(self.client_address[0])

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _read_json(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        length = int(raw_len)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        gw: OpenAIHttpGateway = self.server.gateway  # type: ignore[attr-defined]
        if path == "/health":
            self._send_json(200, gw.health())
            return
        if path in {"/v1/models", "/models"}:
            status, payload = gw.handle_models()
            self._send_json(status, payload)
            return
        if path == "/v1/ruainfer/metrics":
            self._send_json(200, gw.metrics())
            return
        self._send_json(
            404, {"error": {"code": "not_found", "message": f"unknown path {path!r}"}}
        )

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        gw: OpenAIHttpGateway = self.server.gateway  # type: ignore[attr-defined]
        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json(
                400, {"error": {"code": "bad_request", "message": str(exc)}}
            )
            return

        ctrl_meta = {
            "session_id": self.headers.get("X-RUAInfer-Session-Id"),
            "request_id": self.headers.get("X-RUAInfer-Request-Id"),
            "supersede_group": self.headers.get("X-RUAInfer-Supersede-Group"),
            "seq": self.headers.get("X-RUAInfer-Observation-Seq"),
        }
        if path in {"/v1/chat/completions", "/chat/completions"}:
            status, payload = gw.handle_chat_completions(body, control_meta=ctrl_meta)
            self._send_json(status, payload)
            return
        if path in {"/v1/completions", "/completions"}:
            status, payload = gw.handle_completions(body, control_meta=ctrl_meta)
            self._send_json(status, payload)
            return
        if path == "/v1/ruainfer/evict":
            status, payload = gw.handle_evict(body)
            self._send_json(status, payload)
            return
        if path == "/v1/ruainfer/abort":
            status, payload = gw.handle_abort(body)
            self._send_json(status, payload)
            return
        if path.startswith("/v1/ruainfer/sessions/") and path.endswith("/abort"):
            sid = urllib.parse.unquote(
                path[len("/v1/ruainfer/sessions/") : -len("/abort")].strip("/")
            )
            status, payload = gw.handle_abort(body, session_id=sid)
            self._send_json(status, payload)
            return
        if path.startswith("/v1/ruainfer/sessions/") and path.endswith("/evict"):
            sid = urllib.parse.unquote(
                path[len("/v1/ruainfer/sessions/") : -len("/evict")].strip("/")
            )
            merged = dict(body)
            merged.setdefault("session_id", sid)
            merged.setdefault("episode_id", sid)
            status, payload = gw.handle_evict(merged)
            self._send_json(status, payload)
            return
        self._send_json(
            404, {"error": {"code": "not_found", "message": f"unknown path {path!r}"}}
        )


class _TcpOpenAIServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], gateway: OpenAIHttpGateway) -> None:
        self.gateway = gateway
        super().__init__(addr, _OpenAIHttpHandler)


if hasattr(socketserver, "UnixStreamServer"):

    class _UnixOpenAIServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

        def __init__(self, sock_path: str, gateway: OpenAIHttpGateway) -> None:
            self.gateway = gateway
            super().__init__(sock_path, _OpenAIHttpHandler)

else:  # pragma: no cover - Windows fallback
    _UnixOpenAIServer = None  # type: ignore[misc,assignment]


class OpenAIHttpGateway(RoleGateway):
    """OpenAI-compatible HTTP proxy/gateway for ``planner`` and ``observer`` roles."""

    protocol: ClassVar[RoleProtocol] = RoleProtocol.OPENAI_HTTP
    supported_methods: ClassVar[tuple[str, ...]] = (
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/models",
        "/health",
        "/v1/ruainfer/evict",
        "/v1/ruainfer/metrics",
    )

    def __init__(
        self,
        adapter: ModelAdapter,
        *,
        upstream_url: str | None = None,
        chat_handler: CompletionHandler | None = None,
        completion_handler: CompletionHandler | None = None,
        timeout_s: float = 120.0,
        host: str | None = None,
        port: int | None = None,
        unix_socket: str | Path | None = None,
        observation_store: ObservationStore | None = None,
        session_control: SessionControlManager | None = None,
        normalize_spec_sampling: bool = False,
    ) -> None:
        if adapter.role not in OPENAI_HTTP_ROLES:
            raise ConfigError(
                f"OpenAIHttpGateway supports planner/observer, got {adapter.role.value!r}"
            )
        super().__init__(adapter, host=host, port=port, unix_socket=unix_socket)
        self._upstream_url = upstream_url.rstrip("/") if upstream_url else None
        self._chat_handler = chat_handler
        self._completion_handler = completion_handler
        self._timeout_s = float(timeout_s)
        self._observation_store = observation_store
        self._session_control = session_control or SessionControlManager()
        self._normalize_spec_sampling = bool(normalize_spec_sampling)
        self._telemetry = _GatewayTelemetry()
        self._http_client: httpx.Client | None = None
        self._httpd: _TcpOpenAIServer | _UnixOpenAIServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        """Return the bound base URL for this gateway."""
        if self._unix_socket is not None:
            return f"unix://{self._unix_socket}"
        if self._httpd is not None:
            bound_host, bound_port = self._httpd.server_address[:2]
            return f"http://{bound_host}:{bound_port}"
        return f"http://{self._host}:{self._port}"

    def _client(self) -> httpx.Client:
        if self._http_client is None:
            assert self._upstream_url is not None
            self._http_client = httpx.Client(
                base_url=self._upstream_url,
                timeout=self._timeout_s,
                trust_env=False,
            )
        return self._http_client

    def health(self) -> dict[str, Any]:
        """Return readiness status plus live telemetry summary."""
        base = super().health()
        base["upstream_url"] = self._upstream_url
        base["metrics"] = self._telemetry.snapshot()
        return base

    @property
    def observation_store(self) -> ObservationStore | None:
        """Return attached ``ObservationStore`` if configured."""
        return self._observation_store

    @property
    def session_control(self) -> SessionControlManager:
        """Return the gateway ``SessionControlManager``."""
        return self._session_control

    def metrics(self) -> dict[str, Any]:
        """Return gateway telemetry counters."""
        return {
            "role": self.role.value,
            **self._telemetry.snapshot(),
            "session_control": self._session_control.stats(),
        }

    def handle_models(self) -> tuple[int, dict[str, Any]]:
        """Handle ``GET /v1/models``."""
        if self._upstream_url is not None:
            try:
                resp = self._client().get("/v1/models")
                return resp.status_code, resp.json()
            except Exception as exc:
                return 502, {"error": {"code": "upstream_error", "message": str(exc)}}
        return 200, {
            "object": "list",
            "data": [
                {
                    "id": self._adapter.model_id,
                    "object": "model",
                    "owned_by": "ruainfer",
                    "role": self.role.value,
                }
            ],
        }

    def _resolve_frame_refs_in_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._observation_store is None:
            return payload
        messages = payload.get("messages")
        if not isinstance(messages, list):
            return payload
        new_messages: list[Any] = []
        changed = False
        for msg in messages:
            if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
                new_messages.append(msg)
                continue
            new_parts: list[Any] = []
            parts_changed = False
            for part in msg["content"]:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    img_obj = part.get("image_url")
                    if isinstance(img_obj, dict):
                        raw_url = img_obj.get("url") or img_obj.get("frame_ref")
                        ref, _ = parse_frame_uri_options(raw_url)
                        if ref is not None:
                            data_url = self._observation_store.resolve_data_url(raw_url)
                            new_part = {
                                **part,
                                "image_url": {
                                    k: v for k, v in img_obj.items() if k != "frame_ref"
                                }
                                | {"url": data_url},
                            }
                            new_parts.append(new_part)
                            parts_changed = True
                            changed = True
                            continue
                new_parts.append(part)
            new_messages.append({**msg, "content": new_parts} if parts_changed else msg)
        if not changed:
            return payload
        return {**payload, "messages": new_messages}

    def _proxy_post(
        self,
        path: str,
        payload: dict[str, Any],
        local_handler: CompletionHandler | None,
        *,
        control_meta: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        started = time.perf_counter()
        forward_payload = dict(payload)
        body_meta = forward_payload.pop("ruainfer_meta", None)
        merged_meta: dict[str, Any] = dict(control_meta or {})
        if isinstance(body_meta, dict):
            for k, v in body_meta.items():
                if v is not None:
                    merged_meta[k] = v

        raw_seq = merged_meta.get("seq")
        seq_val = int(raw_seq) if raw_seq is not None else None
        sid = merged_meta.get("session_id")
        req_id = merged_meta.get("request_id")
        s_group = merged_meta.get("supersede_group")

        conn_holder: list[http.client.HTTPConnection] = []

        def _abort_upstream() -> None:
            for conn in list(conn_holder):
                sock = getattr(conn, "sock", None)
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                try:
                    conn.close()
                except Exception:
                    pass

        tracked_req = None
        if sid is not None or req_id is not None or s_group is not None:
            tracked_req, stale = self._session_control.begin_request(
                session_id=str(sid or "default"),
                role=self.role.value,
                request_id=str(req_id) if req_id else None,
                supersede_group=str(s_group) if s_group else None,
                seq=seq_val,
                abort_callback=_abort_upstream if self._upstream_url else None,
            )
            if stale is not None:
                return 409, stale

        try:
            try:
                forward_payload = self._resolve_frame_refs_in_payload(forward_payload)
            except KeyError as exc:
                return 404, {"error": {"code": "frame_not_found", "message": str(exc)}}
            if self._normalize_spec_sampling:
                forward_payload = _normalize_spec_sampling_payload(forward_payload)

            if local_handler is not None:
                try:
                    if tracked_req is not None and tracked_req.cancelled.is_set():
                        return 499, {
                            "status": "aborted",
                            "request_id": tracked_req.request_id,
                            "error": {"code": "aborted", "message": "request aborted"},
                        }
                    res = local_handler(forward_payload)
                    if tracked_req is not None and tracked_req.cancelled.is_set():
                        return 499, {
                            "status": "aborted",
                            "request_id": tracked_req.request_id,
                            "error": {"code": "aborted", "message": "request aborted"},
                        }
                    self._telemetry.record_request(
                        res, (time.perf_counter() - started) * 1000.0
                    )
                    return 200, res
                except Exception as exc:
                    self._telemetry.record_failure(
                        (time.perf_counter() - started) * 1000.0
                    )
                    return 500, {
                        "error": {"code": "handler_error", "message": str(exc)}
                    }

            if self._upstream_url is not None:
                if tracked_req is not None:
                    parsed_up = urllib.parse.urlsplit(self._upstream_url)
                    conn_cls = (
                        http.client.HTTPSConnection
                        if parsed_up.scheme == "https"
                        else http.client.HTTPConnection
                    )
                    conn = conn_cls(
                        parsed_up.hostname or "127.0.0.1",
                        parsed_up.port or (443 if parsed_up.scheme == "https" else 80),
                        timeout=self._timeout_s,
                    )
                    conn_holder.append(conn)
                    try:
                        base_prefix = parsed_up.path.rstrip("/")
                        req_path = f"{base_prefix}{path}"
                        body_bytes = json.dumps(forward_payload).encode("utf-8")
                        conn.request(
                            "POST",
                            req_path,
                            body=body_bytes,
                            headers={
                                "Content-Type": "application/json",
                                "Content-Length": str(len(body_bytes)),
                            },
                        )
                        up_resp = conn.getresponse()
                        raw_resp = up_resp.read()
                        data = json.loads(raw_resp.decode("utf-8"))
                        latency_ms = (time.perf_counter() - started) * 1000.0
                        if 200 <= up_resp.status < 300 and isinstance(data, dict):
                            self._telemetry.record_request(data, latency_ms)
                        else:
                            self._telemetry.record_failure(latency_ms)
                        return up_resp.status, data
                    except Exception as exc:
                        if tracked_req.cancelled.is_set():
                            return 499, {
                                "status": "aborted",
                                "request_id": tracked_req.request_id,
                                "error": {
                                    "code": "aborted",
                                    "message": "request aborted",
                                },
                            }
                        self._telemetry.record_failure(
                            (time.perf_counter() - started) * 1000.0
                        )
                        return 502, {
                            "error": {"code": "upstream_error", "message": str(exc)}
                        }
                    finally:
                        conn.close()
                try:
                    resp = self._client().post(path, json=forward_payload)
                    data = resp.json()
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    if 200 <= resp.status_code < 300 and isinstance(data, dict):
                        self._telemetry.record_request(data, latency_ms)
                    else:
                        self._telemetry.record_failure(latency_ms)
                    return resp.status_code, data
                except Exception as exc:
                    self._telemetry.record_failure(
                        (time.perf_counter() - started) * 1000.0
                    )
                    return 502, {
                        "error": {"code": "upstream_error", "message": str(exc)}
                    }

            self._telemetry.record_failure((time.perf_counter() - started) * 1000.0)
            return 503, {
                "error": {
                    "code": "no_upstream",
                    "message": "no upstream engine or local handler configured",
                }
            }
        finally:
            if tracked_req is not None:
                self._session_control.finish_request(tracked_req.request_id)

    def handle_chat_completions(
        self,
        payload: dict[str, Any],
        *,
        control_meta: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Handle ``POST /v1/chat/completions``."""
        return self._proxy_post(
            "/v1/chat/completions",
            payload,
            self._chat_handler,
            control_meta=control_meta,
        )

    def handle_completions(
        self,
        payload: dict[str, Any],
        *,
        control_meta: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Handle ``POST /v1/completions``."""
        return self._proxy_post(
            "/v1/completions",
            payload,
            self._completion_handler,
            control_meta=control_meta,
        )

    def handle_abort(
        self,
        payload: dict[str, Any],
        *,
        session_id: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Handle ``POST /v1/ruainfer/abort`` or session abort."""
        sid = session_id or payload.get("session_id")
        return 200, self._session_control.abort(
            session_id=str(sid) if sid else None,
            role=payload.get("role"),
            request_id=payload.get("request_id"),
            supersede_group=payload.get("supersede_group"),
            reason=str(payload.get("reason") or "client_abort"),
        )

    def handle_evict(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Handle ``POST /v1/ruainfer/evict`` for round or episode KV eviction."""
        episode_id = payload.get("episode_id")
        turn = payload.get("turn")
        mode = str(payload.get("mode", "whole_round"))
        evict_fn = getattr(self._adapter, "evict", None)
        if evict_fn is not None:
            result = evict_fn(episode_id=episode_id, turn=turn, mode=mode)
        else:
            result = {
                "ok": True,
                "role": self.role.value,
                "episode_id": episode_id,
                "turn": turn,
                "mode": mode,
            }
        sid = payload.get("session_id") or episode_id
        should_evict_session = mode == "episode" or bool(
            payload.get("evict_session", False)
        )
        if sid and should_evict_session:
            keep_latest = max(0, int(payload.get("keep_latest", 0)))
            if keep_latest == 0:
                self._session_control.clear_session(str(sid))
            if self._observation_store is not None:
                result["observation_evicted"] = self._observation_store.evict_session(
                    str(sid), keep_latest=keep_latest
                )
        self._telemetry.record_eviction(result)
        return 200, result

    def start(self) -> OpenAIHttpGateway:
        """Start the OpenAI HTTP gateway in a background daemon thread."""
        if self._httpd is not None:
            return self
        if self._unix_socket is not None:
            if _UnixOpenAIServer is None:
                raise RuntimeError(
                    "Unix domain sockets are unsupported on this platform"
                )
            sock_path = Path(self._unix_socket)
            sock_path.parent.mkdir(parents=True, exist_ok=True)
            if sock_path.exists():
                sock_path.unlink()
            self._httpd = _UnixOpenAIServer(str(sock_path), self)
        else:
            self._httpd = _TcpOpenAIServer((self._host, self._port), self)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name=f"ruainfer-openai-{self.role.value}",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop the OpenAI HTTP gateway and close upstream client connections."""
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._http_client is not None:
            self._http_client.close()
            self._http_client = None
        if self._unix_socket is not None:
            try:
                os.unlink(self._unix_socket)
            except OSError:
                pass
