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

"""Pure-CPU tests for ``ruainfer.orchestrator.shim`` against a scripted fake engine."""

from __future__ import annotations

import asyncio
import itertools
import json
from collections import Counter
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pytest

from ruainfer.client import RUAInferClient, raise_for_shim_error, shim_headers
from ruainfer.config import build_deployment_plan, load_config_dict
from ruainfer.core.errors import ShimRejectedError
from ruainfer.orchestrator import StackLauncher
from ruainfer.orchestrator.launcher import manifest_from_deployment_plan
from ruainfer.orchestrator.shim import (
    EndpointLimits,
    LocalControlShim,
    RouteSpec,
    _Admission,
    _Request,
)
from ruainfer.orchestrator.supervisor import pick_free_port

ENDPOINT = "qwen27b"


class FakeEngine:
    """OpenAI-like HTTP server; the request's ``model`` field picks the behaviour.

    ``ok`` answers (``delay`` / ``first_token_delay`` in the body), ``hold`` streams one token
    and waits for the peer to hang up, ``drop_before`` closes without a response,
    ``drop_mid`` closes after one token, ``drop_on`` holds until ``trigger`` and then drops.
    Streams use chunked encoding so a premature close is an error for the client.
    """

    def __init__(self) -> None:
        self.active = 0
        self.peak = 0
        self.seen: list[tuple[str, dict[str, str], dict[str, Any]]] = []
        self.hung_up: list[str] = []
        self.trigger = asyncio.Event()
        self.port = 0
        self._server: asyncio.base_events.Server | None = None

    async def start(self) -> FakeEngine:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def tags(self) -> list[str]:
        return [p.get("tag", "") for _, _, p in self.seen]

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            method, path, _ = (await reader.readline()).decode().split(" ")
            headers: dict[str, str] = {}
            while (line := await reader.readline()) not in (b"\r\n", b""):
                key, _, value = line.decode().partition(":")
                headers[key.strip().lower()] = value.strip()
            length = int(headers.get("content-length", "0"))
            body = await reader.readexactly(length) if length else b""
            if method == "GET":
                data = (
                    {"data": [{"id": "fake"}]}
                    if path.endswith("/models")
                    else {"ok": True}
                )
                await self._json(writer, data)
                return
            payload = json.loads(body)
            self.seen.append((path, headers, payload))
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                await getattr(self, "_" + payload.get("model", "ok"))(
                    payload, reader, writer
                )
            finally:
                self.active -= 1
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    async def _json(self, writer: asyncio.StreamWriter, data: Any) -> None:
        raw = json.dumps(data).encode()
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(raw)}\r\n\r\n".encode()
            + raw
        )
        await writer.drain()

    async def _stream_head(self, writer: asyncio.StreamWriter) -> None:
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n"
        )
        await writer.drain()

    async def _chunk(
        self, writer: asyncio.StreamWriter, event: dict[str, Any] | str
    ) -> None:
        text = event if isinstance(event, str) else json.dumps(event)
        data = f"data: {text}\n\n".encode()
        writer.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        await writer.drain()

    @staticmethod
    def _token(i: int) -> dict[str, Any]:
        return {"choices": [{"index": 0, "delta": {"content": f"t{i}"}}]}

    async def _ok(
        self, payload: dict[str, Any], reader: Any, writer: asyncio.StreamWriter
    ) -> None:
        await asyncio.sleep(payload.get("delay", 0.0))
        if not payload.get("stream"):
            await self._json(
                writer,
                {
                    "choices": [{"message": {"content": "t0 t1 t2"}}],
                    "usage": {"completion_tokens": 3},
                },
            )
            return
        await self._stream_head(writer)
        await asyncio.sleep(payload.get("first_token_delay", 0.0))
        for i in range(3):
            await self._chunk(writer, self._token(i))
            await asyncio.sleep(0.01)
        await self._chunk(writer, "[DONE]")
        writer.write(b"0\r\n\r\n")
        await writer.drain()

    async def _hold(
        self, payload: dict[str, Any], reader: asyncio.StreamReader, writer: Any
    ) -> None:
        if payload.get("stream"):
            await self._stream_head(writer)
            await self._chunk(writer, self._token(0))
        await reader.read()
        self.hung_up.append(payload.get("tag", ""))

    async def _drop_before(
        self, payload: dict[str, Any], reader: Any, writer: Any
    ) -> None:
        return

    async def _drop_mid(
        self, payload: dict[str, Any], reader: Any, writer: Any
    ) -> None:
        await self._stream_head(writer)
        await self._chunk(writer, self._token(0))

    async def _drop_on(self, payload: dict[str, Any], reader: Any, writer: Any) -> None:
        await self._stream_head(writer)
        await self._chunk(writer, self._token(0))
        await self.trigger.wait()


def route(engine: FakeEngine | str, role: str, priority: int, **kw: Any) -> RouteSpec:
    upstream = engine if isinstance(engine, str) else engine.url
    return RouteSpec(
        role=role, endpoint=ENDPOINT, upstream=upstream, priority=priority, **kw
    )


async def until(cond: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not cond():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.01)


class Harness:
    def __init__(self, shim: LocalControlShim, port: int) -> None:
        self.shim = shim
        self.base = f"http://127.0.0.1:{port}"
        self.http = httpx.AsyncClient(timeout=10.0, trust_env=False)

    @property
    def admission(self) -> _Admission:
        return self.shim.admission[ENDPOINT]

    def counts(self, role: str) -> dict[str, int]:
        return dict(self.shim.stats[role].counts)

    async def post(
        self, role: str, payload: dict[str, Any], headers: dict[str, str] | None = None
    ) -> httpx.Response:
        return await self.http.post(
            f"{self.base}/r/{role}/v1/chat/completions", json=payload, headers=headers
        )

    async def stream(
        self,
        role: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
        started: asyncio.Event | None = None,
    ) -> tuple[int, list[Any]]:
        events: list[Any] = []
        async with self.http.stream(
            "POST",
            f"{self.base}/r/{role}/v1/chat/completions",
            json={**payload, "stream": True},
            headers=headers,
        ) as resp:
            if resp.status_code != 200:
                return resp.status_code, [json.loads(await resp.aread())]
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                events.append(
                    line[6:] if line[6:] == "[DONE]" else json.loads(line[6:])
                )
                if started is not None:
                    started.set()
        return 200, events

    async def abort(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        resp = await self.http.post(
            f"{self.base}/v1/ruainfer/sessions/{sid}/abort", json=body
        )
        assert resp.status_code == 200
        return resp.json()


def run_shim(
    routes: list[RouteSpec] | Callable[[FakeEngine], list[RouteSpec]],
    test: Callable[[FakeEngine, Harness], Awaitable[None]],
    *,
    max_num_seqs: int = 1,
    reserved: int = 0,
    **shim_kw: Any,
) -> None:
    async def main() -> None:
        engine = await FakeEngine().start()
        specs = routes(engine) if callable(routes) else routes
        shim = LocalControlShim(
            {r.role: r for r in specs},
            {ENDPOINT: EndpointLimits(max_num_seqs, reserved)},
            **shim_kw,
        )
        harness = Harness(shim, await shim.start())
        try:
            await test(engine, harness)
            await until(
                lambda: (
                    harness.admission.inflight == 0 and not harness.admission.waiting
                )
            )
        finally:
            await harness.http.aclose()
            await shim.aclose()
            await engine.close()

    asyncio.run(main())


@pytest.fixture
def releases(monkeypatch: pytest.MonkeyPatch) -> Counter[int]:
    """Count slot releases per request; a lease released twice shows up as 2."""
    counted: Counter[int] = Counter()
    original = _Admission.release

    def counting(self: _Admission, req: _Request) -> None:
        if req.lease:
            counted[req.seq] += 1
        original(self, req)
        assert self.inflight >= 0 and self.inflight_low >= 0

    monkeypatch.setattr(_Admission, "release", counting)
    return counted


def test_admission_reserves_fast_slots_and_orders_by_priority() -> None:
    async def main() -> None:
        planner = RouteSpec("planner", ENDPOINT, "http://x", priority=3)
        observer = RouteSpec("observer", ENDPOINT, "http://x", priority=1)
        seq = itertools.count()
        adm = _Admission(EndpointLimits(8, 2))
        planners = [_Request(planner, next(seq)) for _ in range(10)]
        for req in planners:
            adm.enqueue(req)
        assert (adm.inflight, adm.inflight_low, len(adm.waiting)) == (6, 6, 4)

        observers = [_Request(observer, next(seq)) for _ in range(3)]
        for req in observers:
            adm.enqueue(req)
        assert adm.inflight == 8
        assert [r.lease for r in observers] == [True, True, False]
        assert adm.waiting[0] is observers[2]

        adm.release(planners[0])
        assert observers[2].lease and not any(r.lease for r in planners[6:])
        adm.release(observers[0])
        assert planners[6].lease and adm.inflight_low == 6

    asyncio.run(main())


def test_waiting_high_priority_keeps_low_priority_queued() -> None:
    async def main() -> None:
        planner = RouteSpec("planner", ENDPOINT, "http://x", priority=3)
        observer = RouteSpec("observer", ENDPOINT, "http://x", priority=1)
        seq = itertools.count()
        adm = _Admission(EndpointLimits(8, 2))
        running = [_Request(observer, next(seq)) for _ in range(8)]
        for req in running:
            adm.enqueue(req)
        low = _Request(planner, next(seq))
        adm.enqueue(low)
        for _ in range(5):
            nxt = _Request(observer, next(seq))
            adm.enqueue(nxt)
            adm.release(running.pop(0))
            running.append(nxt)
            assert nxt.lease and not low.lease
        assert adm.waiting == [low]

    asyncio.run(main())


def test_roles_on_one_endpoint_share_slots() -> None:
    async def body(engine: FakeEngine, h: Harness) -> None:
        planners = [
            asyncio.ensure_future(
                h.stream("planner", {"model": "hold", "tag": f"p{i}"})
            )
            for i in range(8)
        ]
        await until(lambda: engine.active == 6 and len(h.admission.waiting) == 2)
        observers = [
            asyncio.ensure_future(
                h.stream("observer", {"model": "hold", "tag": f"o{i}"})
            )
            for i in range(3)
        ]
        await until(lambda: engine.active == 8 and len(h.admission.waiting) == 3)
        await asyncio.sleep(0.1)
        assert engine.peak == 8 and h.admission.inflight_low == 6
        for task in planners + observers:
            task.cancel()
        await asyncio.gather(*planners, *observers, return_exceptions=True)

    run_shim(
        lambda e: [route(e, "planner", 3), route(e, "observer", 1)],
        body,
        max_num_seqs=8,
        reserved=2,
    )


def test_latest_wins_cuts_inflight_and_queued_frames(releases: Counter[int]) -> None:
    def hdr(seq: int) -> dict[str, str]:
        return shim_headers("s1", obs_seq=seq)

    async def body(engine: FakeEngine, h: Harness) -> None:
        started = asyncio.Event()
        first = asyncio.ensure_future(
            h.stream("observer", {"model": "hold", "tag": "o1"}, hdr(1), started)
        )
        await started.wait()
        second = await h.post("observer", {"model": "ok", "tag": "o2"}, hdr(2))
        status, events = await first
        assert second.status_code == 200
        assert status == 200
        assert events[-1] == {"error": {"type": "stale_dropped", "superseded_by": 2}}
        await until(lambda: "o1" in engine.hung_up)

        hold = asyncio.ensure_future(h.stream("planner", {"model": "hold", "tag": "p"}))
        await until(lambda: engine.active == 1)
        queued = asyncio.ensure_future(
            h.post("observer", {"model": "ok", "tag": "o3"}, hdr(3))
        )
        await until(lambda: len(h.admission.waiting) == 1)
        newer = asyncio.ensure_future(
            h.post("observer", {"model": "ok", "tag": "o4"}, hdr(4))
        )
        dropped = await queued
        assert dropped.status_code == 409
        assert dropped.json() == {
            "error": {"type": "stale_dropped", "superseded_by": 4}
        }
        assert "o3" not in engine.tags()
        hold.cancel()
        assert (await newer).status_code == 200

        late = await h.post("observer", {"model": "ok", "tag": "o2b"}, hdr(2))
        assert late.status_code == 409
        assert late.json()["error"] == {"type": "stale_dropped", "superseded_by": 4}
        assert h.counts("observer")["stale_dropped"] == 3
        await asyncio.gather(hold, return_exceptions=True)

    run_shim(
        lambda e: [
            route(e, "observer", 1, policy="latest_wins", supersede_group="watch"),
            route(e, "planner", 3),
        ],
        body,
    )
    assert releases and set(releases.values()) == {1}


def test_epoch_abort_fences_session_and_resets_am_actor(releases: Counter[int]) -> None:
    resets: list[str] = []

    def am_actor_reset(sid: str) -> dict[str, Any]:
        resets.append(sid)
        return {"ok": True}

    async def body(engine: FakeEngine, h: Harness) -> None:
        old = shim_headers("s1", epoch=0)
        started = asyncio.Event()
        inflight = asyncio.ensure_future(
            h.stream("planner", {"model": "hold", "tag": "p0"}, old, started)
        )
        await started.wait()
        queued = asyncio.ensure_future(
            h.post("planner", {"model": "ok", "tag": "p1"}, old)
        )
        unfenced = asyncio.ensure_future(
            h.post("planner", {"model": "ok", "tag": "p2"}, shim_headers("s1"))
        )
        await until(lambda: len(h.admission.waiting) == 2)

        result = await h.abort("s1", {"min_epoch": 1, "roles": ["planner", "am_actor"]})
        assert result == {
            "min_epoch": 1,
            "cut": {"planner": 2},
            "reset": {"am_actor": {"ok": True}},
        }
        assert resets == ["s1"]
        status, events = await inflight
        assert events[-1] == {"error": {"type": "epoch_fenced", "superseded_by": 1}}
        fenced = await queued
        assert (
            fenced.status_code == 409
            and fenced.json()["error"]["type"] == "epoch_fenced"
        )
        assert (await unfenced).status_code == 200
        await until(lambda: "p0" in engine.hung_up)

        late = await h.post("planner", {"model": "ok"}, old)
        assert late.status_code == 409
        assert late.json() == {"error": {"type": "epoch_fenced", "superseded_by": 1}}
        assert await h.abort("s1", {"min_epoch": 0}) == {
            "min_epoch": 1,
            "cut": {},
            "reset": {},
        }
        assert resets == ["s1"]
        assert h.counts("planner")["epoch_fenced"] == 3

    run_shim(lambda e: [route(e, "planner", 3)], body, am_actor_reset=am_actor_reset)
    assert releases and set(releases.values()) == {1}


def test_client_disconnect_cancels_downstream_and_frees_slot(
    releases: Counter[int],
) -> None:
    async def body(engine: FakeEngine, h: Harness) -> None:
        started = asyncio.Event()
        task = asyncio.ensure_future(
            h.stream("planner", {"model": "hold", "tag": "a"}, None, started)
        )
        await started.wait()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await until(lambda: "a" in engine.hung_up and h.admission.inflight == 0)
        assert h.counts("planner")["client_gone"] == 1
        assert (await h.post("planner", {"model": "ok"})).status_code == 200

        started = asyncio.Event()
        hold = asyncio.ensure_future(
            h.stream("planner", {"model": "hold", "tag": "b"}, None, started)
        )
        await started.wait()
        host, port = h.base.removeprefix("http://").split(":")
        reader, writer = await asyncio.open_connection(host, int(port))
        raw = json.dumps({"model": "ok", "tag": "q"}).encode()
        writer.write(
            b"POST /r/planner/v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
            + f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n\r\n".encode()
            + raw
        )
        await writer.drain()
        await until(lambda: len(h.admission.waiting) == 1)
        writer.close()
        await until(
            lambda: h.counts("planner")["client_gone"] == 2 and not h.admission.waiting
        )
        assert h.admission.inflight == 1 and "q" not in engine.tags()
        hold.cancel()
        await asyncio.gather(hold, return_exceptions=True)

    run_shim(lambda e: [route(e, "planner", 3)], body)
    assert releases and set(releases.values()) == {1}


@pytest.mark.parametrize("mode", ["refused", "drop_before", "drop_mid"])
def test_downstream_failure_releases_slot_once(
    mode: str, releases: Counter[int]
) -> None:
    dead = f"http://127.0.0.1:{pick_free_port()}"

    async def body(engine: FakeEngine, h: Harness) -> None:
        role = "dead" if mode == "refused" else "planner"
        if mode == "drop_mid":
            status, events = await h.stream(role, {"model": mode})
            assert status == 200
            assert events[-1]["error"]["type"] == "upstream_error"
        else:
            resp = await h.post(role, {"model": mode})
            assert resp.status_code == 502
            assert resp.json()["error"]["type"] == "upstream_error"
        await until(lambda: h.admission.inflight == 0)
        assert h.counts(role)["upstream_error"] == 1
        assert (await h.post("planner", {"model": "ok"})).status_code == 200

    run_shim(lambda e: [route(e, "planner", 3), route(dead, "dead", 3)], body)
    assert len(releases) == 2 and set(releases.values()) == {1}


@pytest.mark.parametrize("cut", ["replace", "epoch", "client"])
def test_downstream_failure_racing_a_cut_ends_once(
    cut: str, releases: Counter[int]
) -> None:
    kinds = {
        "replace": "stale_dropped",
        "epoch": "epoch_fenced",
        "client": "client_gone",
    }

    async def body(engine: FakeEngine, h: Harness) -> None:
        started = asyncio.Event()
        task = asyncio.ensure_future(
            h.stream(
                "observer",
                {"model": "drop_on", "tag": "r1"},
                shim_headers("s1", epoch=0, obs_seq=1),
                started,
            )
        )
        await started.wait()
        engine.trigger.set()
        if cut == "replace":
            resp = await h.post(
                "observer", {"model": "ok"}, shim_headers("s1", epoch=1, obs_seq=2)
            )
            assert resp.status_code == 200
        elif cut == "epoch":
            await h.abort("s1", {"min_epoch": 1, "roles": ["observer"]})
        else:
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await until(lambda: h.admission.inflight == 0)
        counts = h.counts("observer")
        assert counts[kinds[cut]] + counts["upstream_error"] == 1
        assert (await h.post("observer", {"model": "ok"})).status_code == 200

    run_shim(
        lambda e: [
            route(e, "observer", 1, policy="latest_wins", supersede_group="watch")
        ],
        body,
    )
    assert releases and set(releases.values()) == {1}


def test_policy_injection_and_passthrough() -> None:
    async def body(engine: FakeEngine, h: Harness) -> None:
        resp = await h.post(
            "observer",
            {"model": "ok", "max_tokens": 10, "messages": []},
            {**shim_headers("s1", obs_seq=1), "Authorization": "Bearer k"},
        )
        assert resp.status_code == 200
        _, headers, payload = engine.seen[-1]
        assert payload["max_tokens"] == 10
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        assert payload["priority"] == 1
        assert headers["authorization"] == "Bearer k"
        assert not any(k.startswith("x-rua-") for k in headers)

        await h.post("observer", {"model": "ok", "priority": 0})
        assert engine.seen[-1][2]["priority"] == 0
        await h.post("planner", {"model": "ok"})
        assert (
            "priority" not in engine.seen[-1][2]
            and "max_tokens" not in engine.seen[-1][2]
        )

        models = await h.http.get(f"{h.base}/r/observer/v1/models")
        assert models.status_code == 200 and models.json()["data"][0]["id"] == "fake"
        assert (await h.http.get(f"{h.base}/r/observer/health")).json() == {"ok": True}
        assert len(engine.seen) == 3

    run_shim(
        lambda e: [
            route(
                e,
                "observer",
                1,
                policy="latest_wins",
                supersede_group="watch",
                overrides={"enable_thinking": False, "max_tokens": 64},
                supports_priority=True,
            ),
            route(e, "planner", 3),
        ],
        body,
        max_num_seqs=2,
    )


def test_ttft_includes_time_queued_in_the_shim() -> None:
    async def body(engine: FakeEngine, h: Harness) -> None:
        planner = asyncio.ensure_future(
            h.post("planner", {"model": "ok", "delay": 2.0})
        )
        await until(lambda: engine.active == 1)
        status, _ = await h.stream(
            "observer", {"model": "ok", "first_token_delay": 0.1}
        )
        assert status == 200 and (await planner).status_code == 200
        metrics = h.shim.metrics()["roles"]
        observer = metrics["observer"]
        assert 1.8 <= observer["ttft_s"]["p50"] <= 2.6
        assert 0.05 <= observer["downstream_first_byte_s"]["p50"] <= 0.5
        assert observer["queue_s"]["p50"] >= 1.7
        assert metrics["planner"]["ttft_s"] == {"n": 0}
        assert metrics["planner"]["e2e_s"]["n"] == 1

    run_shim(lambda e: [route(e, "planner", 3), route(e, "observer", 1)], body)


def test_idle_session_state_is_reclaimed() -> None:
    now = [0.0]

    async def body(engine: FakeEngine, h: Harness) -> None:
        await h.abort("s1", {"min_epoch": 5})
        assert h.shim.sessions["s1"].min_epoch == 5
        now[0] += 301.0
        h.shim.sweep()
        assert "s1" not in h.shim.sessions
        resp = await h.post("planner", {"model": "ok"}, shim_headers("s1", epoch=0))
        assert resp.status_code == 200

    run_shim(lambda e: [route(e, "planner", 3)], body, clock=lambda: now[0])


def _shim_config(gateway_port: int, shim_port: int | None = None) -> dict[str, Any]:
    gateway: dict[str, Any] = {"port": gateway_port}
    if shim_port is not None:
        gateway["shim_port"] = shim_port
    return {
        "name": "shim-test",
        "gateway": gateway,
        "endpoints": {
            ENDPOINT: {
                "backend": "vllm",
                "model": "Qwen/Qwen3.8-27B",
                "port": 33710,
                "max_num_seqs": 8,
                "options": {"reserved_fast_slots": 2},
                "args": {"scheduling_policy": "priority"},
            }
        },
        "roles": {
            "planner": {"endpoint": ENDPOINT, "qos": {"priority": 3}},
            "observer": {
                "endpoint": ENDPOINT,
                "qos": {
                    "priority": 1,
                    "policy": "latest_wins",
                    "supersede_group": "watch",
                },
                "overrides": {"enable_thinking": False},
                "options": {"note": "x"},
            },
            "planner.raw": ENDPOINT,
        },
    }


def test_plan_and_manifest_route_qos_roles_through_shim() -> None:
    cfg = load_config_dict(_shim_config(18080))
    plan = build_deployment_plan(cfg, run_preflight=False)
    assert plan.gateway.shim_url == "http://127.0.0.1:18081"
    assert plan.roles["planner"].qos == {
        "priority": 3,
        "policy": "none",
        "supersede_group": None,
        "supports_priority": True,
        "max_num_seqs": 8,
        "reserved_fast_slots": 2,
    }
    assert plan.roles["planner.raw"].qos is None

    manifest = manifest_from_deployment_plan(plan)
    planner = manifest.require_role("planner")
    assert planner.url == "http://127.0.0.1:18081/r/planner/v1"
    assert planner.extra["upstream_url"] == "http://127.0.0.1:33710/v1"
    assert manifest.require_role("planner.raw").url == "http://127.0.0.1:33710/v1"
    assert manifest.extra["shim_url"] == "http://127.0.0.1:18081"

    shim = LocalControlShim.from_plan(plan)
    assert sorted(shim.routes) == ["observer", "planner"]
    assert shim.routes["observer"].overrides == {"enable_thinking": False}
    assert shim.admission[ENDPOINT].limits == EndpointLimits(8, 2)


@pytest.mark.parametrize(
    "patch, message",
    [
        ({"max_num_seqs": None}, "must set max_num_seqs"),
        ({"options": {"reserved_fast_slots": 8}}, "reserved_fast_slots"),
    ],
)
def test_qos_requires_a_bounded_endpoint(patch: dict[str, Any], message: str) -> None:
    raw = _shim_config(18080)
    raw["endpoints"][ENDPOINT].update(patch)
    with pytest.raises(Exception, match=message):
        load_config_dict(raw)


def test_qos_rejects_role_rpc_endpoints() -> None:
    raw = _shim_config(18080)
    raw["endpoints"]["sam3"] = {
        "backend": "role_worker",
        "api": "segmenter",
        "adapter": "sam3",
        "runtime": "torch",
        "model": "facebook/sam3",
        "port": 29325,
    }
    raw["roles"]["segmenter"] = {"endpoint": "sam3", "qos": {"priority": 2}}
    with pytest.raises(Exception, match="only proxies openai"):
        load_config_dict(raw)


def test_launcher_starts_shim_and_publishes_rewritten_manifest() -> None:
    gateway_port, shim_port = pick_free_port(), pick_free_port()
    cfg = load_config_dict(_shim_config(gateway_port, shim_port))
    launcher = StackLauncher(
        cfg, port=gateway_port, run_preflight=False, persist_state=False
    )
    shim_url = f"http://127.0.0.1:{shim_port}"
    try:
        srv = launcher.start_manifest_only(auto_stop_on_shutdown=False)
        with RUAInferClient.from_url(srv.url) as client:
            assert (
                client.manifest.require_role("observer").url
                == f"{shim_url}/r/observer/v1"
            )
        health = httpx.get(f"{shim_url}/health", trust_env=False)
        assert health.json() == {"ok": True, "roles": ["observer", "planner"]}
    finally:
        launcher.stop()
    with pytest.raises(httpx.TransportError):
        httpx.get(f"{shim_url}/health", trust_env=False, timeout=2.0)


def test_sdk_maps_shim_errors() -> None:
    assert shim_headers("s1", epoch=2, obs_seq=7, supersede_group="watch") == {
        "X-RUA-Session": "s1",
        "X-RUA-Epoch": "2",
        "X-RUA-Obs-Seq": "7",
        "X-RUA-Supersede-Group": "watch",
    }
    raise_for_shim_error({"choices": []})
    raise_for_shim_error({"error": {"type": "invalid_request_error"}})
    with pytest.raises(ShimRejectedError) as info:
        raise_for_shim_error({"error": {"type": "stale_dropped", "superseded_by": 9}})
    assert info.value.kind == "stale_dropped" and info.value.superseded_by == 9
