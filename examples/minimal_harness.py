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

"""Minimal v3 Robot-Use-Agent (RUA) harness built on ``ruainfer.connect()``.

Demonstrates the v3 direct-data-plane architecture:

1. Connect to the lightweight local gateway via ``with ruainfer.connect(...) as rua:``.
2. Write RGB observations once into local ``/dev/shm`` via ``ref = rua.shm.put_rgb(rgb)``.
3. Pass ``ref.file_url`` to the native OpenAI ``planner`` at ``rua.endpoints.planner.base_url``.
4. Pass ``ref`` directly to ``rua.endpoints.grounder.ground(ref, ...)`` and
   ``rua.endpoints.segmenter.segment(ref, ...)`` for zero-copy ``np.memmap`` RPC.

Run on CPU without GPUs::

    python examples/minimal_harness.py --sim-only

Or connect to a live RUAInfer stack launched with ``ruainfer serve``::

    python examples/minimal_harness.py --gateway-url http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import httpx
import numpy as np

import ruainfer
from ruainfer.core.config import ModelConfig
from ruainfer.core.manifest import RoleEndpoint, StackManifest
from ruainfer.core.roles import ModelRole, RoleProtocol
from ruainfer.gateways import GrounderGateway, SegmenterGateway
from ruainfer.media.shm_store import SHM_MEDIA_ROOT_ENV
from ruainfer.models import MolmoAdapter
from ruainfer.models.base import ModelAdapter
from ruainfer.orchestrator.launcher import ManifestHttpServer

ROBOT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "locate_object",
            "description": "Locate and segment an object in the current camera image.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grasp",
            "description": "Move the robot gripper to the grounded object and grasp it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "point_xy": {"type": "array", "items": {"type": "number"}},
                    "box_xyxy": {"type": "array", "items": {"type": "number"}},
                },
                "required": ["point_xy", "box_xyxy"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "place",
            "description": "Move the held object to the target pixel coordinates and release.",
            "parameters": {
                "type": "object",
                "properties": {
                    "point_xy": {"type": "array", "items": {"type": "number"}},
                },
                "required": ["point_xy"],
            },
        },
    },
]


@dataclass
class SimpleTabletopRobot:
    """Minimal tabletop robot with a camera, gripper, and two objects."""

    holding: str | None = None
    bowl_xy: list[float] = field(default_factory=lambda: [260.0, 240.0])
    plate_xy: list[float] = field(default_factory=lambda: [410.0, 240.0])

    def get_camera_rgb(self) -> np.ndarray:
        """Render a synthetic 480x640 RGB image showing the bowl and plate."""
        rgb = np.full((480, 640, 3), 225, dtype=np.uint8)
        bx, by = int(self.bowl_xy[0]), int(self.bowl_xy[1])
        px, py = int(self.plate_xy[0]), int(self.plate_xy[1])
        rgb[py - 28 : py + 28, px - 28 : px + 28] = (245, 245, 245)
        rgb[by - 16 : by + 16, bx - 16 : bx + 16] = (25, 25, 25)
        return rgb

    def grasp(self, point_xy: list[float], box_xyxy: list[float]) -> dict[str, Any]:
        """Grasp the object near ``point_xy`` / ``box_xyxy``."""
        del box_xyxy
        dist = float(
            np.hypot(point_xy[0] - self.bowl_xy[0], point_xy[1] - self.bowl_xy[1])
        )
        if dist <= 25.0:
            self.holding = "black bowl"
        return {"grasped": self.holding is not None, "point_xy": point_xy}

    def place(self, point_xy: list[float]) -> dict[str, Any]:
        """Place the held object at ``point_xy``."""
        if self.holding is not None:
            self.bowl_xy = [float(point_xy[0]), float(point_xy[1])]
            self.holding = None
        return {"placed": True, "at": point_xy}

    def is_done(self) -> bool:
        """Return True once the black bowl rests on the white plate."""
        dist = float(
            np.hypot(
                self.bowl_xy[0] - self.plate_xy[0], self.bowl_xy[1] - self.plate_xy[1]
            )
        )
        return self.holding is None and dist <= 25.0


class _SimSegmenterAdapter(ModelAdapter):
    """Lightweight CPU mock adapter for ``SegmenterGateway`` in ``--sim-only`` mode."""

    adapter_name = "sim_segmenter"
    supported_roles = frozenset({ModelRole.SEGMENTER})
    default_capabilities = ("perceive", "segment")

    def load(self) -> None:
        self._loaded = True

    def segment(
        self,
        image: np.ndarray,
        *,
        text_prompt: str | None = None,
        point_xy: list[float] | tuple[float, float] | None = None,
        min_score: float = 0.2,
    ) -> dict[str, Any]:
        del text_prompt, min_score
        h, w = int(image.shape[0]), int(image.shape[1])
        x, y = (
            (float(point_xy[0]), float(point_xy[1]))
            if point_xy is not None
            else (w * 0.5, h * 0.5)
        )
        x1, y1 = max(0, int(x - 16)), max(0, int(y - 16))
        x2, y2 = min(w, int(x + 16)), min(h, int(y + 16))
        mask = np.zeros((h, w), dtype=bool)
        mask[y1:y2, x1:x2] = True
        return {
            "found": True,
            "mask": mask,
            "box_xyxy": [float(x1), float(y1), float(x2), float(y2)],
            "score": 0.99,
        }


class _SimOpenAIPlannerServer:
    """In-process OpenAI Chat Completions mock server for CPU ``--sim-only`` mode."""

    def __init__(self) -> None:
        self._step = 0
        self._last_located: dict[str, Any] | None = None
        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _write_json(self, status: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._write_json(200, {"ok": True})
                    return
                self._write_json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                raw_len = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(raw_len).decode("utf-8"))
                messages = body.get("messages", [])
                last_tool_payload: dict[str, Any] | None = None
                for msg in reversed(messages):
                    if msg.get("role") == "tool":
                        last_tool_payload = json.loads(msg["content"])
                        break
                if (
                    last_tool_payload
                    and "point_xy" in last_tool_payload
                    and "box_xyxy" in last_tool_payload
                ):
                    server_ref._last_located = last_tool_payload

                step = server_ref._step
                server_ref._step += 1
                if step == 0:
                    call_id, fn_name, fn_args = (
                        "call_1",
                        "locate_object",
                        {"query": "black bowl"},
                    )
                elif step == 1:
                    assert server_ref._last_located is not None
                    call_id, fn_name, fn_args = (
                        "call_2",
                        "grasp",
                        {
                            "point_xy": server_ref._last_located["point_xy"],
                            "box_xyxy": server_ref._last_located["box_xyxy"],
                        },
                    )
                elif step == 2:
                    call_id, fn_name, fn_args = (
                        "call_3",
                        "locate_object",
                        {"query": "white plate"},
                    )
                else:
                    assert server_ref._last_located is not None
                    call_id, fn_name, fn_args = (
                        "call_4",
                        "place",
                        {"point_xy": server_ref._last_located["point_xy"]},
                    )

                self._write_json(
                    200,
                    {
                        "id": f"chatcmpl-sim-{step}",
                        "model": body.get("model", "sim-planner"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": call_id,
                                            "type": "function",
                                            "function": {
                                                "name": fn_name,
                                                "arguments": json.dumps(fn_args),
                                            },
                                        }
                                    ],
                                },
                            }
                        ],
                    },
                )

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> _SimOpenAIPlannerServer:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5.0)


@contextmanager
def _sim_gateway_stack(robot: SimpleTabletopRobot) -> Iterator[tuple[str, Path]]:
    """Launch a complete in-process CPU v3 stack for ``--sim-only`` verification."""

    def fake_grounder_gen(
        image: object, prompt: str, max_tokens: int, skip: bool
    ) -> str:
        del image, max_tokens, skip
        if "black bowl" in prompt:
            x, y = robot.bowl_xy
        else:
            x, y = robot.plate_xy
        nx = int(round(x / 640.0 * 1000.0))
        ny = int(round(y / 480.0 * 1000.0))
        return f'<points coords="1 1 {nx} {ny}">target</points>'

    grounder_adapter = MolmoAdapter(
        ModelConfig(role=ModelRole.GROUNDER, model_id="sim-molmo", port=0),
        generate_fn=fake_grounder_gen,
    )
    seg_adapter = _SimSegmenterAdapter(
        ModelConfig(role=ModelRole.SEGMENTER, model_id="sim-fastseg", port=0)
    )
    seg_adapter.load()

    with tempfile.TemporaryDirectory(prefix="ruainfer_sim_shm_") as tmp_dir:
        shm_dir = Path(tmp_dir)
        prev_shm_env = os.environ.get(SHM_MEDIA_ROOT_ENV)
        os.environ[SHM_MEDIA_ROOT_ENV] = str(shm_dir)
        try:
            with (
                _SimOpenAIPlannerServer() as planner_srv,
                GrounderGateway(grounder_adapter) as grounder_gw,
                SegmenterGateway(seg_adapter) as segmenter_gw,
            ):
                manifest = StackManifest(
                    stack="sim-harness",
                    hardware="cpu",
                    roles={
                        "planner": RoleEndpoint(
                            url=planner_srv.base_url,
                            protocol=RoleProtocol.OPENAI_HTTP.value,
                            model_id="sim-planner",
                            endpoint_id="planner",
                        ),
                        "grounder": RoleEndpoint(
                            url=grounder_gw.url,
                            protocol=RoleProtocol.ROLE_RPC.value,
                            model_id="sim-molmo",
                            endpoint_id="grounder",
                        ),
                        "segmenter": RoleEndpoint(
                            url=segmenter_gw.url,
                            protocol=RoleProtocol.ROLE_RPC.value,
                            model_id="sim-fastseg",
                            endpoint_id="segmenter",
                        ),
                    },
                )
                with ManifestHttpServer(manifest, host="127.0.0.1", port=0) as gw_srv:
                    yield gw_srv.url, shm_dir
        finally:
            if prev_shm_env is None:
                os.environ.pop(SHM_MEDIA_ROOT_ENV, None)
            else:
                os.environ[SHM_MEDIA_ROOT_ENV] = prev_shm_env


def _next_tool_call(
    planner_base_url: str,
    planner_model: str,
    messages: list[dict[str, Any]],
    frame_file_url: str,
) -> tuple[str, str, dict[str, Any]]:
    turn_messages = [
        *messages,
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Current observation:"},
                {"type": "image_url", "image_url": {"url": frame_file_url}},
            ],
        },
    ]
    resp = httpx.post(
        f"{planner_base_url.rstrip('/')}/chat/completions",
        json={
            "model": planner_model,
            "messages": turn_messages,
            "tools": ROBOT_TOOLS,
            "tool_choice": "required",
            "max_tokens": 1024,
            "temperature": 0.0,
        },
        timeout=60.0,
        trust_env=False,
    )
    resp.raise_for_status()
    msg = resp.json()["choices"][0]["message"]
    tool_calls = msg.get("tool_calls") or []
    if not tool_calls:
        raise RuntimeError(f"planner returned no tool_calls: {msg!r}")
    tc = tool_calls[0]
    return tc["id"], tc["function"]["name"], json.loads(tc["function"]["arguments"])


def run_harness(
    *,
    gateway_url: str | None = None,
    instruction: str = "pick up the black bowl and place it on the white plate",
    max_turns: int = 8,
    shm_root: str | Path | None = None,
    stop_on_exit: bool = False,
) -> dict[str, Any]:
    """Run a clean v3 Tool-Calling Robot-Use-Agent episode until task completion."""
    robot = SimpleTabletopRobot()
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You control a tabletop robot using locate_object, grasp, and place tools. "
                "Always call locate_object(query) to obtain exact pixel coordinates before "
                "calling grasp or place; never estimate pixel coordinates directly."
            ),
        },
        {"role": "user", "content": instruction},
    ]
    trace: list[dict[str, Any]] = []

    def _run_loop(conn_url: str, resolved_shm_root: str | Path | None) -> None:
        with ruainfer.connect(conn_url, shm_root=resolved_shm_root) as rua:
            planner = rua.endpoints.planner
            planner_model = planner.model_id or "planner"

            for turn in range(max_turns):
                if robot.is_done():
                    break

                rgb = robot.get_camera_rgb()
                ref = rua.shm.put_rgb(rgb)
                call_id, tool_name, args = _next_tool_call(
                    planner.base_url,
                    planner_model,
                    messages,
                    ref.file_url,
                )

                if tool_name == "locate_object":
                    pt = rua.endpoints.grounder.ground(
                        ref, query=args["query"], mode="point"
                    )
                    seg = (
                        rua.endpoints.segmenter.segment(ref, point_xy=pt.point_xy)
                        if pt.found and pt.point_xy is not None
                        else None
                    )
                    result: dict[str, Any] = {
                        "found": bool(pt.found),
                        "point_xy": pt.point_xy,
                        "box_xyxy": (
                            seg.boxes_xyxy[0] if seg and seg.boxes_xyxy else None
                        ),
                    }
                elif tool_name == "grasp":
                    result = robot.grasp(args["point_xy"], args["box_xyxy"])
                elif tool_name == "place":
                    result = robot.place(args["point_xy"])
                else:
                    raise ValueError(f"Unknown tool: {tool_name}")

                trace.append(
                    {
                        "turn": turn + 1,
                        "tool": tool_name,
                        "args": args,
                        "result": result,
                        "shm_uri": ref.shm_uri,
                    }
                )
                messages.append(
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": tool_name,
                                    "arguments": json.dumps(args),
                                },
                            }
                        ],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(result),
                    }
                )

            if stop_on_exit:
                rua.stop()

    if gateway_url is None:
        with _sim_gateway_stack(robot) as (sim_url, sim_shm_dir):
            _run_loop(sim_url, shm_root or sim_shm_dir)
    else:
        _run_loop(gateway_url, shm_root)

    return {
        "mode": "live" if gateway_url else "sim-only",
        "success": robot.is_done(),
        "turns": len(trace),
        "trace": trace,
    }


def main() -> int:
    """CLI entrypoint for the minimal v3 RUA harness example."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gateway-url",
        default=None,
        help="Live RUAInfer gateway URL (e.g. http://127.0.0.1:8080).",
    )
    parser.add_argument(
        "--sim-only",
        action="store_true",
        help="Run locally on CPU with simulated perception & planner.",
    )
    parser.add_argument(
        "--instruction",
        default="pick up the black bowl and place it on the white plate",
    )
    parser.add_argument(
        "--stop-on-exit",
        action="store_true",
        help="Call rua.stop() at the end of the episode.",
    )
    args = parser.parse_args()
    url = None if args.sim_only or not args.gateway_url else args.gateway_url
    out = run_harness(
        gateway_url=url,
        instruction=args.instruction,
        stop_on_exit=args.stop_on_exit,
    )
    print(json.dumps(out, indent=2))
    return 0 if out["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
