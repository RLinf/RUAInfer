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

"""LocalControlShim: per-endpoint admission, Latest-Wins and Control-Epoch for openai roles.

The shim is an asyncio HTTP/1.1 reverse proxy. Each ``openai`` role with ``qos`` is served
under ``/r/<role>/...`` and forwarded to its engine. Cancelling a request means closing its
downstream connection; vLLM then stops decoding and keeps the prefix cache.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import re
import threading
import time
import urllib.parse
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any

import httpx

from ruainfer.config import DeploymentPlan

logger = logging.getLogger("ruainfer.shim")

LOW_PRIORITY = 3
SESSION_IDLE_S = 300.0
SHIM_METRICS_PATH = "/v1/ruainfer/metrics"
_ABORT_RE = re.compile(r"^/v1/ruainfer/sessions/([^/]+)/abort$")
_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-connection",
        "transfer-encoding",
        "te",
        "trailer",
        "upgrade",
        "host",
        "content-length",
    }
)
_TERMINAL = frozenset({"done", "cut", "failed"})
_SAMPLE_KEYS = ("queue_s", "ttft_s", "downstream_first_byte_s", "tpot_s", "e2e_s")
_COUNT_KEYS = ("stale_dropped", "epoch_fenced", "client_gone", "upstream_error")


@dataclass(frozen=True)
class RouteSpec:
    """One ``openai`` role served by the shim."""

    role: str
    endpoint: str
    upstream: str
    priority: int
    policy: str = "none"
    supersede_group: str | None = None
    overrides: Mapping[str, Any] = field(default_factory=dict)
    supports_priority: bool = False


@dataclass(frozen=True)
class EndpointLimits:
    """Slot budget of one engine endpoint, shared by every role bound to it."""

    max_num_seqs: int
    reserved_fast_slots: int = 0


class _HttpError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class _ClientGone(Exception):
    pass


class _Request:
    """Lifecycle of one admitted request; the terminal state is written once."""

    def __init__(
        self,
        route: RouteSpec,
        seq: int,
        *,
        session: str | None = None,
        group: str | None = None,
        obs_seq: int | None = None,
        epoch: int | None = None,
    ) -> None:
        loop = asyncio.get_running_loop()
        self.route = route
        self.seq = seq
        self.session = session
        self.group = group
        self.obs_seq = obs_seq
        self.epoch = epoch
        self.state = "queued"
        self.reason: tuple[str, int | None] | None = None
        self.lease = False
        self.response_started = False
        self.granted: asyncio.Future[None] = loop.create_future()
        self.cut_signal: asyncio.Future[None] = loop.create_future()

    @property
    def low(self) -> bool:
        return self.route.priority >= LOW_PRIORITY

    def cut(self, kind: str, superseded_by: int | None = None) -> bool:
        if self.state in _TERMINAL:
            return False
        self.state = "cut"
        self.reason = (kind, superseded_by)
        if not self.cut_signal.done():
            self.cut_signal.set_result(None)
        return True

    def finish(self, state: str) -> bool:
        if self.state in _TERMINAL:
            return False
        self.state = state
        return True


class _Admission:
    """Per-endpoint slot accounting: P3/P4 never hold more than ``max - reserved`` slots."""

    def __init__(self, limits: EndpointLimits) -> None:
        self.limits = limits
        self.inflight = 0
        self.inflight_low = 0
        self.waiting: list[_Request] = []

    def _fits(self, req: _Request) -> bool:
        if self.inflight >= self.limits.max_num_seqs:
            return False
        low_cap = self.limits.max_num_seqs - self.limits.reserved_fast_slots
        return not (req.low and self.inflight_low >= low_cap)

    def enqueue(self, req: _Request) -> None:
        self.waiting.append(req)
        self.waiting.sort(key=lambda w: (w.route.priority, w.seq))
        self._dispatch()

    def remove(self, req: _Request) -> None:
        if req in self.waiting:
            self.waiting.remove(req)

    def release(self, req: _Request) -> None:
        if not req.lease:
            return
        req.lease = False
        self.inflight -= 1
        if req.low:
            self.inflight_low -= 1
        self._dispatch()

    def _dispatch(self) -> None:
        for req in list(self.waiting):
            if self.inflight >= self.limits.max_num_seqs:
                return
            if req.state != "queued" or not self._fits(req):
                continue
            self.waiting.remove(req)
            req.lease = True
            req.state = "inflight"
            self.inflight += 1
            if req.low:
                self.inflight_low += 1
            req.granted.set_result(None)


@dataclass
class _Session:
    min_epoch: int = 0
    latest: dict[str, int] = field(default_factory=dict)
    last_seen: float = 0.0
    active: set[_Request] = field(default_factory=set)


class _RoleStats:
    def __init__(self) -> None:
        self.samples: dict[str, deque[float]] = {
            k: deque(maxlen=4096) for k in _SAMPLE_KEYS
        }
        self.counts: dict[str, int] = dict.fromkeys(_COUNT_KEYS, 0)

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.counts)
        for key, values in self.samples.items():
            ordered = sorted(values)
            if not ordered:
                out[key] = {"n": 0}
                continue

            def pct(q: float, ordered: list[float] = ordered) -> float:
                return ordered[
                    min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))
                ]

            out[key] = {
                "n": len(ordered),
                "p50": pct(0.50),
                "p95": pct(0.95),
                "p99": pct(0.99),
            }
        return out


def _error_body(
    kind: str, superseded_by: int | None = None, message: str | None = None
) -> dict:
    err: dict[str, Any] = {"type": kind}
    if superseded_by is not None:
        err["superseded_by"] = superseded_by
    if message:
        err["message"] = message
    return {"error": err}


def _int_header(headers: Mapping[str, str], name: str) -> int | None:
    raw = headers.get(name)
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise _HttpError(400, f"{name} must be an integer, got {raw!r}") from exc


def _has_generated_content(event: Mapping[str, Any]) -> bool:
    for choice in event.get("choices") or []:
        delta = choice.get("delta") or {}
        if delta.get("content") or delta.get("reasoning_content") or choice.get("text"):
            return True
    return False


async def _read_request(
    reader: asyncio.StreamReader,
) -> tuple[str, str, dict[str, str], bytes] | None:
    line = await reader.readline()
    if not line:
        return None
    parts = line.decode("latin-1").rstrip("\r\n").split(" ")
    if len(parts) != 3:
        raise _HttpError(400, "malformed request line")
    method, target, _ = parts
    headers: dict[str, str] = {}
    while True:
        raw = await reader.readline()
        if raw in (b"\r\n", b"\n", b""):
            break
        key, _, value = raw.decode("latin-1").partition(":")
        headers[key.strip().lower()] = value.strip()
    if "chunked" in headers.get("transfer-encoding", "").lower():
        raise _HttpError(411, "chunked request bodies are not supported")
    length = int(headers.get("content-length") or 0)
    body = await reader.readexactly(length) if length else b""
    return method, target, headers, body


def _head(status: int, headers: Mapping[str, str]) -> bytes:
    lines = [f"HTTP/1.1 {status} {HTTPStatus(status).phrase}"]
    lines += [f"{k}: {v}" for k, v in headers.items()]
    lines += ["Connection: close", "", ""]
    return "\r\n".join(lines).encode("latin-1")


async def _write(writer: asyncio.StreamWriter, data: bytes) -> None:
    try:
        writer.write(data)
        await writer.drain()
    except (ConnectionError, OSError) as exc:
        raise _ClientGone() from exc


async def _send(
    writer: asyncio.StreamWriter, status: int, body: bytes, content_type: str
) -> None:
    head = _head(
        status, {"Content-Type": content_type, "Content-Length": str(len(body))}
    )
    await _write(writer, head + body)


async def _send_json(writer: asyncio.StreamWriter, status: int, payload: Any) -> None:
    await _send(writer, status, json.dumps(payload).encode("utf-8"), "application/json")


class LocalControlShim:
    """Admission, Latest-Wins, Control-Epoch, policy injection and metrics on one event loop.

    Args:
        routes: Served roles by name.
        limits: Slot budgets by endpoint name; every route's endpoint must be present.
        am_actor_reset: Blocking ``reset(session_id)`` called when an abort names ``am_actor``.
        clock: Time source for session idle reclaim.
        session_idle_s: Idle seconds after which a session's epoch and obs_seq state is dropped.
    """

    def __init__(
        self,
        routes: Mapping[str, RouteSpec],
        limits: Mapping[str, EndpointLimits],
        *,
        am_actor_reset: Callable[[str], Mapping[str, Any]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        session_idle_s: float = SESSION_IDLE_S,
    ) -> None:
        self.routes = dict(routes)
        self.admission = {name: _Admission(lim) for name, lim in limits.items()}
        missing = {r.endpoint for r in self.routes.values()} - set(self.admission)
        if missing:
            raise ValueError(
                f"routes reference endpoints without limits: {sorted(missing)}"
            )
        self.am_actor_reset = am_actor_reset
        self.clock = clock
        self.session_idle_s = session_idle_s
        self.sessions: dict[str, _Session] = {}
        self.stats = {role: _RoleStats() for role in self.routes}
        self._seq = itertools.count()
        self._client: httpx.AsyncClient | None = None
        self._server: asyncio.base_events.Server | None = None
        self._sweeper: asyncio.Task[None] | None = None

    @classmethod
    def from_plan(
        cls,
        plan: DeploymentPlan,
        *,
        am_actor_reset: Callable[[str], Mapping[str, Any]] | None = None,
    ) -> LocalControlShim:
        """Build routes and limits from the roles of ``plan`` that set ``qos``."""
        routes: dict[str, RouteSpec] = {}
        limits: dict[str, EndpointLimits] = {}
        for role, binding in plan.roles.items():
            if binding.qos is None:
                continue
            qos = binding.qos
            routes[role] = RouteSpec(
                role=role,
                endpoint=binding.endpoint,
                upstream=binding.base_url.rstrip("/"),
                priority=int(qos["priority"]),
                policy=str(qos.get("policy", "none")),
                supersede_group=qos.get("supersede_group"),
                overrides={
                    k: v for k, v in binding.overrides.items() if k != "options"
                },
                supports_priority=bool(qos.get("supports_priority")),
            )
            limits[binding.endpoint] = EndpointLimits(
                max_num_seqs=int(qos["max_num_seqs"]),
                reserved_fast_slots=int(qos.get("reserved_fast_slots", 0)),
            )
        return cls(routes, limits, am_actor_reset=am_actor_reset)

    async def start(self, host: str = "127.0.0.1", port: int = 0) -> int:
        """Bind the proxy on the running loop and return the bound port."""
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(None, connect=10.0),
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=64),
            trust_env=False,
        )
        self._server = await asyncio.start_server(self._handle, host, port)
        self._sweeper = asyncio.ensure_future(self._sweep_forever())
        return int(self._server.sockets[0].getsockname()[1])

    async def aclose(self) -> None:
        """Stop accepting, cut every request and close the downstream client."""
        if self._sweeper is not None:
            self._sweeper.cancel()
        if self._server is not None:
            self._server.close()
        for session in self.sessions.values():
            for req in list(session.active):
                self._cut(req, "client_gone")
        if self._client is not None:
            await self._client.aclose()

    def metrics(self) -> dict[str, Any]:
        """Per-role latency percentiles and termination counters, plus slot usage."""
        return {
            "roles": {role: s.summary() for role, s in self.stats.items()},
            "endpoints": {
                name: {
                    "inflight": adm.inflight,
                    "inflight_low": adm.inflight_low,
                    "waiting": len(adm.waiting),
                    "max_num_seqs": adm.limits.max_num_seqs,
                    "reserved_fast_slots": adm.limits.reserved_fast_slots,
                }
                for name, adm in self.admission.items()
            },
        }

    def sweep(self) -> None:
        """Drop idle sessions that hold no requests."""
        now = self.clock()
        for sid in [
            sid
            for sid, s in self.sessions.items()
            if not s.active and now - s.last_seen > self.session_idle_s
        ]:
            del self.sessions[sid]

    async def _sweep_forever(self) -> None:
        while True:
            await asyncio.sleep(min(30.0, self.session_idle_s))
            self.sweep()

    def _session(self, sid: str) -> _Session:
        self.sweep()
        session = self.sessions.setdefault(sid, _Session())
        session.last_seen = self.clock()
        return session

    def _cut(self, req: _Request, kind: str, superseded_by: int | None = None) -> bool:
        if not req.cut(kind, superseded_by):
            return False
        self.admission[req.route.endpoint].remove(req)
        self.stats[req.route.role].counts[kind] += 1
        return True

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            try:
                request = await _read_request(reader)
            except _HttpError as exc:
                await _send_json(
                    writer, exc.status, _error_body("bad_request", message=str(exc))
                )
                return
            except (asyncio.IncompleteReadError, ValueError, ConnectionError):
                return
            if request is None:
                return
            method, target, headers, body = request
            parts = urllib.parse.urlsplit(target)
            path = parts.path
            if path == "/health":
                await _send_json(
                    writer, 200, {"ok": True, "roles": sorted(self.routes)}
                )
                return
            if path == SHIM_METRICS_PATH and method == "GET":
                await _send_json(writer, 200, self.metrics())
                return
            abort = _ABORT_RE.match(path)
            if abort and method == "POST":
                await self._abort(urllib.parse.unquote(abort.group(1)), body, writer)
                return
            if path.startswith("/r/"):
                role, _, rest = path[3:].partition("/")
                route = self.routes.get(role)
                if route is None:
                    await _send_json(
                        writer, 404, _error_body("unknown_role", message=role)
                    )
                    return
                upstream_target = (
                    "/" + rest + (f"?{parts.query}" if parts.query else "")
                )
                if method == "POST" and rest.startswith("v1/"):
                    await self._proxy_admitted(
                        route, upstream_target, headers, body, reader, writer
                    )
                else:
                    await self._passthrough(
                        route, method, upstream_target, headers, body, writer
                    )
                return
            await _send_json(writer, 404, _error_body("not_found", message=path))
        except _HttpError as exc:
            try:
                await _send_json(
                    writer, exc.status, _error_body("bad_request", message=str(exc))
                )
            except _ClientGone:
                pass
        except _ClientGone:
            pass
        except Exception:
            logger.exception("shim request failed")
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass

    def _inject(self, route: RouteSpec, payload: dict[str, Any]) -> dict[str, Any]:
        out = dict(payload)
        for key, value in route.overrides.items():
            if key == "enable_thinking":
                kwargs = dict(out.get("chat_template_kwargs") or {})
                kwargs.setdefault("enable_thinking", value)
                out["chat_template_kwargs"] = kwargs
            else:
                out.setdefault(key, value)
        if route.supports_priority:
            out.setdefault("priority", route.priority)
        return out

    @staticmethod
    def _forward_headers(headers: Mapping[str, str]) -> dict[str, str]:
        return {
            k: v
            for k, v in headers.items()
            if k not in _HOP_HEADERS and not k.startswith("x-rua-")
        }

    async def _passthrough(
        self,
        route: RouteSpec,
        method: str,
        target: str,
        headers: Mapping[str, str],
        body: bytes,
        writer: asyncio.StreamWriter,
    ) -> None:
        assert self._client is not None
        try:
            resp = await self._client.request(
                method,
                route.upstream + target,
                headers=self._forward_headers(headers),
                content=body,
            )
        except httpx.HTTPError as exc:
            await _send_json(
                writer, 502, _error_body("upstream_error", message=str(exc))
            )
            return
        await _send(
            writer,
            resp.status_code,
            resp.content,
            resp.headers.get("content-type", "application/octet-stream"),
        )

    async def _proxy_admitted(
        self,
        route: RouteSpec,
        target: str,
        headers: Mapping[str, str],
        body: bytes,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        t_arrival = time.monotonic()
        try:
            payload = json.loads(body) if body else {}
        except ValueError as exc:
            raise _HttpError(400, f"request body is not JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise _HttpError(400, "request body must be a JSON object")
        sid = headers.get("x-rua-session") or None
        epoch = _int_header(headers, "x-rua-epoch")
        obs_seq = _int_header(headers, "x-rua-obs-seq")
        group = None
        if route.policy == "latest_wins":
            group = headers.get("x-rua-supersede-group") or route.supersede_group
        stats = self.stats[route.role]
        stream = bool(payload.get("stream"))

        session = self._session(sid) if sid else None
        if session is not None:
            if epoch is not None and epoch < session.min_epoch:
                stats.counts["epoch_fenced"] += 1
                await _send_json(
                    writer, 409, _error_body("epoch_fenced", session.min_epoch)
                )
                return
            if group is not None and obs_seq is not None:
                latest = session.latest.get(group)
                if latest is not None and obs_seq < latest:
                    stats.counts["stale_dropped"] += 1
                    await _send_json(writer, 409, _error_body("stale_dropped", latest))
                    return
                session.latest[group] = obs_seq
                for other in list(session.active):
                    if (
                        other.group == group
                        and other.obs_seq is not None
                        and other.obs_seq < obs_seq
                    ):
                        self._cut(other, "stale_dropped", obs_seq)

        req = _Request(
            route,
            next(self._seq),
            session=sid,
            group=group if session is not None and obs_seq is not None else None,
            obs_seq=obs_seq,
            epoch=epoch,
        )
        if session is not None:
            session.active.add(req)
        admission = self.admission[route.endpoint]
        watch = asyncio.ensure_future(reader.read(1))

        def _on_client_eof(fut: asyncio.Future[bytes]) -> None:
            if not fut.cancelled():
                self._cut(req, "client_gone")

        watch.add_done_callback(_on_client_eof)
        try:
            admission.enqueue(req)
            await asyncio.wait(
                {req.granted, req.cut_signal}, return_when=asyncio.FIRST_COMPLETED
            )
            if req.state == "cut":
                await self._reply_cut(req, writer, stream)
                return
            stats.samples["queue_s"].append(time.monotonic() - t_arrival)
            payload = self._inject(route, payload)
            forward = asyncio.ensure_future(
                self._forward(req, target, headers, payload, stream, writer, t_arrival)
            )
            await asyncio.wait(
                {forward, req.cut_signal}, return_when=asyncio.FIRST_COMPLETED
            )
            if not forward.done():
                forward.cancel()
            await asyncio.gather(forward, return_exceptions=True)
            exc = None if forward.cancelled() else forward.exception()
            if isinstance(exc, _ClientGone):
                self._cut(req, "client_gone")
            elif exc is not None and req.finish("failed"):
                stats.counts["upstream_error"] += 1
                if not isinstance(exc, httpx.HTTPError):
                    logger.warning("shim forward for %s failed: %r", route.role, exc)
                await self._reply_failed(req, writer, stream, str(exc))
            if req.state == "cut":
                await self._reply_cut(req, writer, stream)
        finally:
            watch.cancel()
            admission.remove(req)
            admission.release(req)
            if session is not None:
                session.active.discard(req)
                session.last_seen = self.clock()

    async def _reply_cut(
        self, req: _Request, writer: asyncio.StreamWriter, stream: bool
    ) -> None:
        assert req.reason is not None
        kind, superseded_by = req.reason
        if kind == "client_gone":
            return
        body = _error_body(kind, superseded_by)
        try:
            if not req.response_started:
                await _send_json(writer, 409, body)
            elif stream:
                await _write(writer, f"data: {json.dumps(body)}\n\n".encode())
        except _ClientGone:
            pass

    async def _reply_failed(
        self, req: _Request, writer: asyncio.StreamWriter, stream: bool, message: str
    ) -> None:
        body = _error_body("upstream_error", message=message)
        try:
            if not req.response_started:
                await _send_json(writer, 502, body)
            elif stream:
                await _write(writer, f"data: {json.dumps(body)}\n\n".encode())
        except _ClientGone:
            pass

    async def _forward(
        self,
        req: _Request,
        target: str,
        headers: Mapping[str, str],
        payload: dict[str, Any],
        stream: bool,
        writer: asyncio.StreamWriter,
        t_arrival: float,
    ) -> None:
        assert self._client is not None
        stats = self.stats[req.route.role]
        t_forward = time.monotonic()
        request = self._client.build_request(
            "POST",
            req.route.upstream + target,
            headers=self._forward_headers(headers),
            content=json.dumps(payload).encode("utf-8"),
        )
        resp = await self._client.send(request, stream=True)
        try:
            if not stream or resp.status_code != 200:
                data = await resp.aread()
                t_done = time.monotonic()
                stats.samples["downstream_first_byte_s"].append(t_done - t_forward)
                if not req.finish("done"):
                    return
                content_type = resp.headers.get("content-type", "application/json")
                await _send(writer, resp.status_code, data, content_type)
                stats.samples["e2e_s"].append(time.monotonic() - t_arrival)
                if resp.status_code == 200:
                    try:
                        completion = int(json.loads(data)["usage"]["completion_tokens"])
                    except (ValueError, KeyError, TypeError):
                        completion = 0
                    if completion > 0:
                        stats.samples["tpot_s"].append(
                            (t_done - t_forward) / completion
                        )
                return

            content_type = resp.headers.get("content-type", "text/event-stream")
            first_byte = True
            pending = b""
            arrivals: list[float] = []
            async for chunk in resp.aiter_bytes():
                if first_byte:
                    stats.samples["downstream_first_byte_s"].append(
                        time.monotonic() - t_forward
                    )
                    first_byte = False
                if req.state != "inflight":
                    return
                if not req.response_started:
                    await _write(writer, _head(200, {"Content-Type": content_type}))
                    req.response_started = True
                await _write(writer, chunk)
                pending += chunk
                *lines, pending = pending.split(b"\n")
                for line in lines:
                    line = line.strip()
                    if not line.startswith(b"data: {"):
                        continue
                    try:
                        event = json.loads(line[6:])
                    except ValueError:
                        continue
                    if _has_generated_content(event):
                        now = time.monotonic()
                        if not arrivals:
                            stats.samples["ttft_s"].append(now - t_arrival)
                        arrivals.append(now)
            if not req.finish("done"):
                return
            if not req.response_started:
                await _write(writer, _head(200, {"Content-Type": content_type}))
                req.response_started = True
            stats.samples["e2e_s"].append(time.monotonic() - t_arrival)
            if len(arrivals) > 1:
                stats.samples["tpot_s"].append(
                    (arrivals[-1] - arrivals[0]) / (len(arrivals) - 1)
                )
        finally:
            await resp.aclose()

    async def _abort(self, sid: str, body: bytes, writer: asyncio.StreamWriter) -> None:
        try:
            payload = json.loads(body) if body else {}
        except ValueError as exc:
            raise _HttpError(400, f"abort body is not JSON: {exc}") from exc
        min_epoch = payload.get("min_epoch") if isinstance(payload, dict) else None
        if not isinstance(min_epoch, int) or isinstance(min_epoch, bool):
            raise _HttpError(400, "abort body needs an integer min_epoch")
        roles = payload.get("roles")
        if roles is not None and not (
            isinstance(roles, list) and all(isinstance(r, str) for r in roles)
        ):
            raise _HttpError(400, "roles must be a list of role names")
        session = self._session(sid)
        if min_epoch < session.min_epoch:
            await _send_json(
                writer, 200, {"min_epoch": session.min_epoch, "cut": {}, "reset": {}}
            )
            return
        session.min_epoch = min_epoch
        targets = set(roles) if roles is not None else {*self.routes, "am_actor"}
        cut: dict[str, int] = {}
        for req in list(session.active):
            role = req.route.role
            if role in targets and req.epoch is not None and req.epoch < min_epoch:
                if self._cut(req, "epoch_fenced", min_epoch):
                    cut[role] = cut.get(role, 0) + 1
        reset: dict[str, Any] = {}
        if "am_actor" in targets and self.am_actor_reset is not None:
            try:
                result = await asyncio.get_running_loop().run_in_executor(
                    None, self.am_actor_reset, sid
                )
                reset["am_actor"] = dict(result)
            except Exception as exc:
                reset["am_actor"] = {"ok": False, "error": str(exc)}
        await _send_json(
            writer, 200, {"min_epoch": min_epoch, "cut": cut, "reset": reset}
        )


class ShimServer:
    """Run a ``LocalControlShim`` on its own event loop thread inside the launcher process."""

    def __init__(
        self,
        shim_factory: Callable[[], LocalControlShim],
        *,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self._factory = shim_factory
        self.host = host
        self.port = int(port)
        self.shim: LocalControlShim | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> ShimServer:
        """Bind the shim and return once it accepts connections."""
        if self._thread is not None:
            return self
        loop = asyncio.new_event_loop()
        ready = threading.Event()
        failure: list[BaseException] = []

        def _run() -> None:
            asyncio.set_event_loop(loop)

            async def _boot() -> None:
                self.shim = self._factory()
                self.port = await self.shim.start(self.host, self.port)

            try:
                loop.run_until_complete(_boot())
            except BaseException as exc:
                failure.append(exc)
                ready.set()
                return
            ready.set()
            loop.run_forever()
            loop.run_until_complete(self.shim.aclose())
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

        self._loop = loop
        self._thread = threading.Thread(target=_run, name="ruainfer-shim", daemon=True)
        self._thread.start()
        ready.wait()
        if failure:
            self._thread.join()
            self._thread = None
            raise failure[0]
        return self

    def stop(self) -> None:
        """Cut in-flight requests, close the shim and join its thread."""
        if self._thread is None or self._loop is None:
            return
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=10.0)
        self._thread = None
        self._loop = None
