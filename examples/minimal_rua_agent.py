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

"""Minimal closed-loop Robot-Use-Agent (RUA) built on the RUAInfer SDK.

Shows how a standalone robot stack connects camera sensors, 3D kinematics, and
reactive control loops to RUAInfer's role endpoints without depending on RPent:

1. ``observations.put(...)`` streams multi-camera frames & robot state once.
2. ``planner`` decides the next high-level manipulation skill (``pick`` / ``place``).
3. ``grounder`` locates the target pixel ``[x, y]`` and ``segmenter`` extracts its mask.
4. ``pixel_to_3d(...)`` back-projects the grounded region into a 3D robot waypoint.
5. While moving, an asynchronous ``observer`` check watches for scene disturbances
   (here, the bowl slides during the first reach), calling ``sessions.abort(...)``
   to cancel stale planning before immediately re-grounding and completing the grasp.

Run on CPU right out of the box::

    python examples/minimal_rua_agent.py --sim-only

Or drive real GPU endpoints launched with ``ruainfer serve``::

    python examples/minimal_rua_agent.py --gateway-url http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np

from ruainfer.client import RUAInferClient


@dataclass
class TabletopRobot:
    """Tiny simulated 3D tabletop robot for end-to-end RUA loop verification."""

    ee_xyz: list[float] = field(default_factory=lambda: [0.25, 0.00, 0.30])
    holding: str | None = None
    objects_xyz: dict[str, list[float]] = field(
        default_factory=lambda: {
            "black bowl": [0.42, -0.10, 0.05],
            "white plate": [0.55, 0.14, 0.04],
        }
    )
    step_count: int = 0
    _disturbed_once: bool = False

    def capture_rgbd(self) -> tuple[np.ndarray, np.ndarray]:
        """Render a synthetic 480x640 RGB frame and metric depth map."""
        rgb = np.full((480, 640, 3), 220, dtype=np.uint8)
        depth = np.full((480, 640), 0.75, dtype=np.float32)
        for name, (x, y, _z) in self.objects_xyz.items():
            px = int(np.clip(320 + y * 500, 30, 610))
            py = int(np.clip(240 + (x - 0.45) * 400, 30, 450))
            color = (25, 25, 25) if "bowl" in name else (245, 245, 245)
            rgb[py - 16 : py + 16, px - 16 : px + 16] = color
            depth[py - 16 : py + 16, px - 16 : px + 16] = 0.65
        return rgb, depth

    def pixel_to_3d(self, point_xy: list[float], depth: np.ndarray) -> list[float]:
        """Back-project 2D pixel ``[x, y]`` using depth into robot base frame ``[X, Y, Z]``."""
        col = int(np.clip(round(point_xy[0]), 0, depth.shape[1] - 1))
        row = int(np.clip(round(point_xy[1]), 0, depth.shape[0] - 1))
        d = float(depth[row, col])
        x = 0.45 + (row - 240) / 400.0
        y = (col - 320) / 500.0
        z = max(0.04, round(0.70 - d, 3))
        return [round(x, 3), round(y, 3), round(z, 3)]

    def step_toward(
        self, target_xyz: list[float], *, simulate_disturbance: bool
    ) -> bool:
        """Advance the arm toward ``target_xyz``; returns True if an external disturbance happened."""
        self.step_count += 1
        # Simulate dynamic object slip on step 1 to showcase Observer abort & replanning.
        if simulate_disturbance and not self._disturbed_once and self.holding is None:
            self._disturbed_once = True
            self.objects_xyz["black bowl"][1] += 0.12
            return True
        self.ee_xyz = list(target_xyz)
        if self.holding is not None:
            self.objects_xyz[self.holding] = list(self.ee_xyz)
        return False

    def grasp(self, obj_name: str) -> None:
        self.holding = obj_name

    def release(self) -> None:
        if self.holding is not None:
            self.objects_xyz[self.holding] = list(self.ee_xyz)
            self.holding = None

    def is_done(self) -> bool:
        bowl = self.objects_xyz["black bowl"]
        plate = self.objects_xyz["white plate"]
        dist = float(np.linalg.norm(np.array(bowl[:2]) - np.array(plate[:2])))
        return self.holding is None and dist < 0.03

    def state(self) -> dict[str, Any]:
        return {
            "ee_xyz": list(self.ee_xyz),
            "holding": self.holding,
            "step": self.step_count,
        }


class _SimulatedRUAInferClient:
    """In-process mock implementing the exact RUAInferClient API for CPU simulation."""

    def __init__(self, robot: TabletopRobot) -> None:
        self._robot = robot
        self.planner_url: str | None = None
        self.observer_url: str | None = None
        self.observations = self
        self.grounder = self
        self.segmenter = self
        self.sessions = self

    def __enter__(self) -> _SimulatedRUAInferClient:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def put(
        self,
        session_id: str,
        *,
        frames: dict[str, np.ndarray],
        state: dict[str, Any] | None = None,
        max_side: int | None = None,
    ) -> dict[str, Any]:
        del session_id, state, max_side
        return {"ok": True, "cameras": list(frames)}

    def ground(self, image: np.ndarray, query: str, mode: str = "manipulation") -> Any:
        del image, mode
        key = "black bowl" if "bowl" in query else "white plate"
        x, y, _ = self._robot.objects_xyz[key]
        px = float(np.clip(320 + y * 500, 0, 639))
        py = float(np.clip(240 + (x - 0.45) * 400, 0, 479))
        return SimpleNamespace(found=True, point_xy=[px, py])

    def segment(self, image: np.ndarray, point_xy: list[float] | None = None) -> Any:
        del image
        x0, y0 = point_xy or [320.0, 240.0]
        return SimpleNamespace(
            found=True,
            boxes_xyxy=[[max(0.0, x0 - 16), max(0.0, y0 - 16), x0 + 16, y0 + 16]],
        )

    def abort(self, session_id: str, **kwargs: Any) -> dict[str, Any]:
        return {"ok": True, "session_id": session_id, **kwargs}

    def evict(self, session_id: str, **kwargs: Any) -> dict[str, Any]:
        return {"ok": True, "session_id": session_id, **kwargs}


def _choose_next_skill(
    infer: Any, robot_state: dict[str, Any], instruction: str
) -> dict[str, str]:
    """Ask the OpenAI-compatible planner role (or deterministic fallback in sim-only mode)."""
    if getattr(infer, "planner_url", None):
        resp = httpx.post(
            f"{infer.planner_url}/chat/completions",
            json={
                "model": "planner",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Return JSON with keys 'skill' (pick|place) and 'target'."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Task: {instruction}. Robot state: {robot_state}",
                    },
                ],
                "max_tokens": 64,
                "temperature": 0.0,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return json.loads(content)
    if robot_state["holding"] is None:
        return {"skill": "pick", "target": "black bowl"}
    return {"skill": "place", "target": "white plate"}


def run_rua_episode(
    *,
    gateway_url: str | None = None,
    instruction: str = "pick up the black bowl and place it on the white plate",
    session_id: str = "ep-demo-0",
    max_turns: int = 6,
) -> dict[str, Any]:
    """Run a complete closed-loop Robot-Use-Agent pick-and-place episode."""
    robot = TabletopRobot()
    client_ctx = (
        RUAInferClient.from_url(gateway_url)
        if gateway_url
        else _SimulatedRUAInferClient(robot)
    )
    events: list[dict[str, Any]] = []
    replanned = False

    with client_ctx as infer:
        for turn in range(1, max_turns + 1):
            rgb, depth = robot.capture_rgbd()
            # 1. Stream current camera frame + proprioception to RUAInfer observation ring
            infer.observations.put(
                session_id,
                frames={"agentview": rgb},
                state=robot.state(),
                max_side=512,
            )

            # 2. Planner chooses next physical skill
            plan = _choose_next_skill(infer, robot.state(), instruction)
            target = plan["target"]

            # 3. Ground 2D point + segment region, then lift to 3D waypoint
            pt = infer.grounder.ground(rgb, query=target, mode="manipulation")
            if not pt.found or pt.point_xy is None:
                raise RuntimeError(f"Failed to ground {target!r}")
            seg = infer.segmenter.segment(rgb, point_xy=pt.point_xy)
            target_xyz = robot.pixel_to_3d(pt.point_xy, depth)

            # 4. Execute arm motion; on disturbance, Observer triggers abort & replan
            disturbed = robot.step_toward(
                target_xyz, simulate_disturbance=(not gateway_url)
            )
            if disturbed:
                replanned = True
                infer.sessions.abort(
                    session_id, role="planner", reason="target_shifted"
                )
                events.append(
                    {
                        "turn": turn,
                        "skill": plan["skill"],
                        "target": target,
                        "target_xyz": target_xyz,
                        "action": "observer_abort_and_replan",
                    }
                )
                continue

            if plan["skill"] == "pick":
                robot.grasp(target)
            elif plan["skill"] == "place":
                robot.release()

            events.append(
                {
                    "turn": turn,
                    "skill": plan["skill"],
                    "target": target,
                    "boxes": seg.boxes_xyxy,
                    "target_xyz": target_xyz,
                    "holding": robot.holding,
                }
            )
            if robot.is_done():
                break

        # 5. Evict session KV cache & observation buffers cleanly on episode end
        infer.sessions.evict(session_id, episode_id=session_id, mode="whole_round")

    return {
        "mode": "live" if gateway_url else "sim-only",
        "success": robot.is_done(),
        "replanned": replanned,
        "turns": len(events),
        "events": events,
    }


def main() -> int:
    """CLI entrypoint for the standalone closed-loop RUA example."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gateway-url",
        default=None,
        help="Live RUAInfer gateway URL (e.g. http://127.0.0.1:8080).",
    )
    parser.add_argument(
        "--sim-only",
        action="store_true",
        help="Run the closed-loop robot simulation on CPU without live GPU servers.",
    )
    parser.add_argument(
        "--instruction",
        default="pick up the black bowl and place it on the white plate",
    )
    args = parser.parse_args()
    url = None if args.sim_only or not args.gateway_url else args.gateway_url
    result = run_rua_episode(gateway_url=url, instruction=args.instruction)
    print(json.dumps(result, indent=2))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
