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

"""Minimal standalone Robot-Use-Agent (RUA) loop using the RUAInfer SDK.

Demonstrates how any third-party agent framework can decouple model serving from
robot control without depending on RPent internals:

1. Start the inference stack: ``ruainfer serve --config configs/stacks/lento/a800_8gpu.yaml``
2. Run this script against the RUAInfer gateway URL (or pass ``--dry-run`` on CPU).
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import httpx
import numpy as np

from ruainfer.client import RUAInferClient


def run_minimal_loop(
    gateway_url: str,
    *,
    instruction: str = "pick up the black bowl and place it on the plate",
    session_id: str = "demo-ep-0",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run one closed-loop RUA sense -> ground -> segment -> plan -> evict turn."""
    # Synthetic RGB camera frame (replace with your robot camera driver output).
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)

    if dry_run:
        return {
            "dry_run": True,
            "gateway_url": gateway_url,
            "session_id": session_id,
            "instruction": instruction,
            "rgb_shape": list(rgb.shape),
        }

    with RUAInferClient.from_url(gateway_url) as client:
        # 1. Inspect discovered role endpoints and health.
        health = client.health()

        # 2. Upload camera observation once and obtain reusable frame_ref handles.
        obs_receipt = client.observations.put(
            session_id,
            frames={"agentview": rgb},
            max_side=512,
        )

        # 3. Ground & segment target objects over binary Role RPC.
        ground_res = client.grounder.ground(rgb, query="black bowl", mode="point")
        seg_boxes: list[list[float]] = []
        if ground_res.found and ground_res.point_xy is not None:
            seg_res = client.segmenter.segment(rgb, point_xy=ground_res.point_xy)
            seg_boxes = seg_res.boxes_xyxy

        # 4. Call the OpenAI-compatible planner role URL for the next action plan.
        planner_reply = None
        if client.planner_url:
            resp = httpx.post(
                f"{client.planner_url}/chat/completions",
                json={
                    "model": "planner",
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a robot planner. Return concise action steps.",
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Task: {instruction}. Grounded point={ground_res.point_xy}, "
                                f"boxes={seg_boxes}."
                            ),
                        },
                    ],
                    "max_tokens": 128,
                    "temperature": 0.0,
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            planner_reply = resp.json()["choices"][0]["message"]["content"]

        # 5. Manage in-flight cancellation / episode KV eviction cleanly at turn boundaries.
        client.sessions.evict(session_id, episode_id=session_id, mode="whole_round")

        return {
            "dry_run": False,
            "health": health,
            "planner_url": client.planner_url,
            "observer_url": client.observer_url,
            "observation_receipt": obs_receipt,
            "ground_point": ground_res.point_xy,
            "segment_boxes": seg_boxes,
            "planner_reply": planner_reply,
        }


def main() -> int:
    """CLI entrypoint for the minimal RUAInfer SDK example."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8080")
    parser.add_argument(
        "--instruction",
        default="pick up the black bowl and place it on the plate",
    )
    parser.add_argument("--session-id", default="demo-ep-0")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate imports and construct a synthetic observation without connecting.",
    )
    args = parser.parse_args()
    result = run_minimal_loop(
        args.gateway_url,
        instruction=args.instruction,
        session_id=args.session_id,
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
