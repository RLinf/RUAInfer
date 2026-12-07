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

"""Integration tests for RUAInfer control-plane offload across gateways and SDK."""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import numpy as np

from ruainfer.client import RUAInferClient
from ruainfer.core.config import ModelConfig
from ruainfer.core.manifest import RoleEndpoint, StackManifest
from ruainfer.core.roles import ModelRole, RoleProtocol
from ruainfer.gateways import (
    AMActorGateway,
    GrounderGateway,
    OpenAIHttpGateway,
    SegmenterGateway,
)
from ruainfer.models.base import ModelAdapter
from ruainfer.orchestrator.launcher import ManifestHttpServer
from ruainfer.session import ObservationStore, SessionControlManager


class _FakePlannerAdapter(ModelAdapter):
    role = ModelRole.PLANNER
    adapter_name = "fake_planner"

    def load(self) -> None:
        return None

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "role": self.role.value}


class _FakeGrounderAdapter(ModelAdapter):
    role = ModelRole.GROUNDER
    adapter_name = "fake_grounder"

    def load(self) -> None:
        return None

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "role": self.role.value}

    def ground(
        self, image: Any, query: str, *, mode: str = "point", **kwargs: Any
    ) -> dict[str, Any]:
        del query, mode, kwargs
        assert isinstance(image, np.ndarray)
        return {
            "found": True,
            "point_xy": [12.0, 24.0],
            "image_size": list(image.shape[:2]),
        }

    def verify(
        self, image: Any, query: str | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        del query, kwargs
        return {"match": isinstance(image, np.ndarray), "score": 0.99}


class _FakeSegmenterAdapter(ModelAdapter):
    role = ModelRole.SEGMENTER
    adapter_name = "fake_segmenter"

    def load(self) -> None:
        return None

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "role": self.role.value}

    def perceive(
        self, observation_id: str, frames: list[dict[str, Any]], **kwargs: Any
    ) -> dict[str, Any]:
        del observation_id, kwargs
        out_frames = []
        for f in frames:
            rgb = f["rgb"]
            assert isinstance(rgb, np.ndarray)
            mask = np.zeros(rgb.shape[:2], dtype=bool)
            mask[1:4, 1:4] = True
            out_frames.append(
                [
                    {
                        "valid_mask": mask,
                        "score": 0.95,
                        "category": "bowl",
                        "mask_area": 9,
                    }
                ]
            )
        return {"frames": out_frames}

    def segment(self, image: Any, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        assert isinstance(image, np.ndarray)
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[0:2, 0:2] = True
        return {"found": True, "mask": mask, "bbox": [0.0, 0.0, 2.0, 2.0], "score": 0.9}


class _FakeAMAdapter(ModelAdapter):
    role = ModelRole.AM_ACTOR
    adapter_name = "fake_am"

    def load(self) -> None:
        return None

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "role": self.role.value}

    def act(
        self, observation: dict[str, Any], *, instruction: str = "", **kwargs: Any
    ) -> dict[str, Any]:
        del instruction, kwargs
        hist = observation.get("history_frames", [])
        return {
            "actions": [[float(len(hist)), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
            "horizon": 1,
        }


def test_cross_role_frame_ref_stale_drop_and_abort() -> None:
    """Upload once to ObservationStore, reuse across roles, stale-drop and abort."""
    obs_store = ObservationStore()
    ctrl = SessionControlManager()

    seen_data_urls: list[str] = []

    def _chat_handler(payload: dict[str, Any]) -> dict[str, Any]:
        for msg in payload.get("messages", []):
            if isinstance(msg.get("content"), list):
                for part in msg["content"]:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        seen_data_urls.append(part["image_url"]["url"])
        return {
            "id": "chatcmpl-test",
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }

    # Slow upstream HTTP server to test real active abort closing TCP request
    aborted_upstream = threading.Event()

    class _SlowUpstreamHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            aborted_upstream.wait(timeout=3.0)
            body = b'{"choices":[{"message":{"content":"done"}}]}'
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass

    slow_upstream = ThreadingHTTPServer(("127.0.0.1", 0), _SlowUpstreamHandler)
    slow_thread = threading.Thread(target=slow_upstream.serve_forever, daemon=True)
    slow_thread.start()
    slow_url = f"http://127.0.0.1:{slow_upstream.server_port}"

    planner_gw = OpenAIHttpGateway(
        _FakePlannerAdapter(ModelConfig(role=ModelRole.PLANNER, model_id="fake-qwen")),
        upstream_url=slow_url,
        host="127.0.0.1",
        port=0,
        observation_store=obs_store,
        session_control=ctrl,
    ).start()
    observer_gw = OpenAIHttpGateway(
        _FakePlannerAdapter(ModelConfig(role=ModelRole.OBSERVER, model_id="fake-qwen")),
        chat_handler=_chat_handler,
        host="127.0.0.1",
        port=0,
        observation_store=obs_store,
        session_control=ctrl,
    ).start()
    grounder_gw = GrounderGateway(
        _FakeGrounderAdapter(
            ModelConfig(role=ModelRole.GROUNDER, model_id="fake-molmo")
        ),
        host="127.0.0.1",
        port=0,
        observation_store=obs_store,
        session_control=ctrl,
    ).start()
    segmenter_gw = SegmenterGateway(
        _FakeSegmenterAdapter(
            ModelConfig(role=ModelRole.SEGMENTER, model_id="fake-sam")
        ),
        host="127.0.0.1",
        port=0,
        observation_store=obs_store,
        session_control=ctrl,
    ).start()
    am_gw = AMActorGateway(
        _FakeAMAdapter(ModelConfig(role=ModelRole.AM_ACTOR, model_id="fake-vla")),
        host="127.0.0.1",
        port=0,
        observation_store=obs_store,
        session_control=ctrl,
    ).start()

    manifest = StackManifest(
        stack="lento",
        hardware="cpu",
        roles={
            "planner": RoleEndpoint(
                url=planner_gw.url, protocol=RoleProtocol.OPENAI_HTTP.value
            ),
            "observer": RoleEndpoint(
                url=observer_gw.url, protocol=RoleProtocol.OPENAI_HTTP.value
            ),
            "grounder": grounder_gw.role_endpoint(),
            "segmenter": segmenter_gw.role_endpoint(),
            "am_actor": am_gw.role_endpoint(),
        },
    )
    gw_server = ManifestHttpServer(
        manifest,
        host="127.0.0.1",
        port=0,
        observation_store=obs_store,
        session_control=ctrl,
        role_gateways={"planner": planner_gw, "observer": observer_gw},
    ).start()

    try:
        with RUAInferClient.from_url(gw_server.url) as client:
            rgb = np.full((16, 16, 3), 64, dtype=np.uint8)
            put1 = client.observations.put("ep_test", frames={"front": rgb}, seq=1)
            put2 = client.observations.put("ep_test", frames={"front": rgb}, seq=2)
            ref1 = put1["frames"][0]["frame_ref"]
            assert put2["frames"][0]["frame_ref"] == ref1
            assert put2["frames"][0]["deduplicated"] is True

            # Reuse frame_ref on Grounder, Segmenter, and AMActor sliding window
            g_res = client.grounder.ground(query="bowl", frame_ref=ref1)
            assert g_res.found and g_res.point_xy == [12.0, 24.0]

            s_res = client.segmenter.segment(point_xy=g_res.point_xy, frame_ref=ref1)
            assert s_res.found and s_res.mask is not None

            p_res = client.segmenter.perceive(
                "obs_1", [{"camera": "front", "frame_ref": ref1}]
            )
            assert len(p_res.masks) == 1

            act_res = client.am_actor.act(
                {},
                instruction="pick bowl",
                session_id="ep_test",
                window_length=2,
            )
            assert act_res.actions[0][0] == 2.0

            # Observer resolves ruainfer://frame/<id> & drops stale seq=3 after seq=5
            r_ok = httpx.post(
                f"{observer_gw.url}/v1/chat/completions",
                headers={
                    "X-RUAInfer-Session-Id": "ep_test",
                    "X-RUAInfer-Supersede-Group": "obs",
                    "X-RUAInfer-Observation-Seq": "5",
                },
                json={
                    "model": "fake-qwen",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"ruainfer://frame/{ref1}?max_side=8&format=png"
                                    },
                                },
                            ],
                        }
                    ],
                },
                timeout=5.0,
            )
            assert r_ok.status_code == 200
            assert seen_data_urls and seen_data_urls[0].startswith("data:image/")

            r_stale = httpx.post(
                f"{observer_gw.url}/v1/chat/completions",
                headers={
                    "X-RUAInfer-Session-Id": "ep_test",
                    "X-RUAInfer-Supersede-Group": "obs",
                    "X-RUAInfer-Observation-Seq": "3",
                },
                json={"model": "fake-qwen", "messages": []},
                timeout=5.0,
            )
            assert r_stale.status_code == 409
            assert r_stale.json()["status"] == "stale_dropped"

            # Active abort closes slow upstream request cleanly
            planner_status: list[int] = []

            def _call_slow_planner() -> None:
                resp = httpx.post(
                    f"{planner_gw.url}/v1/chat/completions",
                    headers={
                        "X-RUAInfer-Session-Id": "ep_test",
                        "X-RUAInfer-Request-Id": "req-slow-1",
                    },
                    json={"model": "fake-qwen", "messages": []},
                    timeout=5.0,
                )
                planner_status.append(resp.status_code)

            t = threading.Thread(target=_call_slow_planner, daemon=True)
            t.start()
            time.sleep(0.15)
            ab_res = client.sessions.abort("ep_test", role="planner")
            assert ab_res["ok"] is True
            t.join(timeout=2.0)
            assert planner_status == [499]

            # Round-mode evict on planner gateway must NOT wipe active ObservationStore frames
            round_ev = httpx.post(
                f"{planner_gw.url}/v1/ruainfer/evict",
                json={"episode_id": "ep_test", "turn": 1, "mode": "whole_round"},
                timeout=5.0,
            )
            assert round_ev.status_code == 200
            assert "observation_evicted" not in round_ev.json()
            assert client.observations.get_window("ep_test", length=4) != []

            # keep_latest > 0 via sessions/{id}/evict prunes older frames without clearing all
            keep_ev = client.sessions.evict(
                "ep_test", turn=1, mode="whole_round", keep_latest=1
            )
            assert keep_ev["ok"] is True
            assert len(client.observations.get_window("ep_test", length=4)) == 1
            ev_res = client.sessions.evict("ep_test")
            assert ev_res["ok"] is True
            assert client.observations.get_window("ep_test") == []
    finally:
        aborted_upstream.set()
        gw_server.stop()
        planner_gw.stop()
        observer_gw.stop()
        grounder_gw.stop()
        segmenter_gw.stop()
        am_gw.stop()
        slow_upstream.shutdown()
        slow_upstream.server_close()
