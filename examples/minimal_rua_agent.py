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

"""Minimal Tool-Calling Robot-Use-Agent (RUA) built on RUAInfer.

Think of a Robot-Use-Agent like a Computer-Use-Agent, except the tools talk to
perception models and physical robot actuators:

1. ``planner`` (OpenAI-compatible VLM) looks at the scene and chooses a tool call.
2. ``locate_object(query)`` calls ``infer.grounder.ground`` + ``infer.segmenter.segment``
   to return pixel coordinates ``point_xy`` and bounding box ``box_xyxy``.
3. ``grasp(...)`` and ``place(...)`` execute the physical robot motion using those coordinates.
4. When done, ``infer.sessions.evict(session_id)`` frees episode KV cache.

Run on CPU without GPUs::

    python examples/minimal_rua_agent.py --sim-only

Or connect to a live RUAInfer stack launched with ``ruainfer serve``::

    python examples/minimal_rua_agent.py --gateway-url http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import base64
import json
import struct
import zlib
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np

from ruainfer.client import RUAInferClient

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


class _SimRUAInferClient:
    """In-process mock matching RUAInferClient's interface for ``--sim-only`` mode."""

    def __init__(self, robot: SimpleTabletopRobot) -> None:
        self._robot = robot
        self.planner_url: str | None = None
        self.grounder = self
        self.segmenter = self
        self.sessions = self

    def __enter__(self) -> _SimRUAInferClient:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def ground(self, image: np.ndarray, query: str, mode: str = "point") -> Any:
        del image, mode
        pt = self._robot.bowl_xy if "bowl" in query else self._robot.plate_xy
        return SimpleNamespace(found=True, point_xy=list(pt))

    def segment(self, image: np.ndarray, point_xy: list[float] | None = None) -> Any:
        del image
        x0, y0 = point_xy or [320.0, 240.0]
        return SimpleNamespace(
            found=True,
            boxes_xyxy=[[x0 - 16.0, y0 - 16.0, x0 + 16.0, y0 + 16.0]],
        )

    def evict(self, session_id: str, **kwargs: Any) -> dict[str, Any]:
        return {"ok": True, "session_id": session_id, **kwargs}


def _encode_png_data_url(rgb: np.ndarray) -> str:
    """Encode a uint8 RGB array as a PNG data URL with zero Pillow dependency."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[r].tobytes() for r in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack("!I", len(data))
            + tag
            + data
            + struct.pack("!I", zlib.crc32(tag + data))
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _next_tool_call(
    infer: Any,
    messages: list[dict[str, Any]],
    rgb: np.ndarray,
    step_idx: int,
    last_located: dict[str, Any] | None,
) -> tuple[str, str, dict[str, Any]]:
    """Ask the OpenAI planner endpoint (or simulated planner) for the next tool call."""
    if getattr(infer, "planner_url", None):
        req_messages = list(messages)
        if step_idx == 0:
            req_messages = [
                messages[0],
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": messages[1]["content"]},
                        {
                            "type": "image_url",
                            "image_url": {"url": _encode_png_data_url(rgb)},
                        },
                    ],
                },
            ]
        resp = httpx.post(
            f"{infer.planner_url}/chat/completions",
            json={
                "model": "planner",
                "messages": req_messages,
                "tools": ROBOT_TOOLS,
                "tool_choice": "auto",
                "max_tokens": 256,
                "temperature": 0.0,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        msg = resp.json()["choices"][0]["message"]
        tc = (msg.get("tool_calls") or [])[0]
        return tc["id"], tc["function"]["name"], json.loads(tc["function"]["arguments"])

    # Transparent 4-turn simulated planner sequence for CPU --sim-only verification:
    if step_idx == 0:
        return "call_1", "locate_object", {"query": "black bowl"}
    if step_idx == 1:
        assert last_located is not None
        return (
            "call_2",
            "grasp",
            {
                "point_xy": last_located["point_xy"],
                "box_xyxy": last_located["box_xyxy"],
            },
        )
    if step_idx == 2:
        return "call_3", "locate_object", {"query": "white plate"}
    assert last_located is not None
    return "call_4", "place", {"point_xy": last_located["point_xy"]}


def run_rua_agent(
    *,
    gateway_url: str | None = None,
    instruction: str = "pick up the black bowl and place it on the white plate",
    session_id: str = "ep-0",
    max_turns: int = 8,
) -> dict[str, Any]:
    """Run a clean Tool-Calling Robot-Use-Agent episode until task completion."""
    robot = SimpleTabletopRobot()
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "You control a tabletop robot using locate_object, grasp, and place tools.",
        },
        {"role": "user", "content": instruction},
    ]
    trace: list[dict[str, Any]] = []
    last_located: dict[str, Any] | None = None

    client_ctx = (
        RUAInferClient.from_url(gateway_url)
        if gateway_url
        else _SimRUAInferClient(robot)
    )
    with client_ctx as infer:
        for turn in range(max_turns):
            if robot.is_done():
                break

            rgb = robot.get_camera_rgb()
            call_id, tool_name, args = _next_tool_call(
                infer, messages, rgb, turn, last_located
            )

            if tool_name == "locate_object":
                pt = infer.grounder.ground(rgb, query=args["query"], mode="point")
                seg = (
                    infer.segmenter.segment(rgb, point_xy=pt.point_xy)
                    if pt.found and pt.point_xy is not None
                    else None
                )
                result: dict[str, Any] = {
                    "found": bool(pt.found),
                    "point_xy": pt.point_xy,
                    "box_xyxy": seg.boxes_xyxy[0] if seg and seg.boxes_xyxy else None,
                }
                last_located = result
            elif tool_name == "grasp":
                result = robot.grasp(args["point_xy"], args["box_xyxy"])
            elif tool_name == "place":
                result = robot.place(args["point_xy"])
            else:
                raise ValueError(f"Unknown tool: {tool_name}")

            trace.append(
                {"turn": turn + 1, "tool": tool_name, "args": args, "result": result}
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
                {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)}
            )

        infer.sessions.evict(session_id, episode_id=session_id, mode="whole_round")

    return {
        "mode": "live" if gateway_url else "sim-only",
        "success": robot.is_done(),
        "turns": len(trace),
        "trace": trace,
    }


def main() -> int:
    """CLI entrypoint for the minimal Tool-Calling RUA example."""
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
    args = parser.parse_args()
    url = None if args.sim_only or not args.gateway_url else args.gateway_url
    out = run_rua_agent(gateway_url=url, instruction=args.instruction)
    print(json.dumps(out, indent=2))
    return 0 if out["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
