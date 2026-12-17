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

"""Minimal opt-in RPent ``POST /call`` glue adapter for RUAInfer gateways."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from ruainfer.core.errors import RpcError
from ruainfer.utils.rpc.codec import (
    JSON_CONTENT_TYPE,
    MSGPACK_CONTENT_TYPE,
    decode_payload,
    encode_payload,
)

RPENT_MSGPACK_CONTENT_TYPE = "application/vnd.rpent.msgpack.v1"
_CT_MAP = {
    RPENT_MSGPACK_CONTENT_TYPE: MSGPACK_CONTENT_TYPE,
    JSON_CONTENT_TYPE: JSON_CONTENT_TYPE,
}


def _build_methods(gateway: Any) -> dict[str, Callable[..., Any]]:
    from ruainfer.gateways.grounder import GrounderGateway
    from ruainfer.gateways.segmenter import SegmenterGateway

    if isinstance(gateway, GrounderGateway):

        def molmo_ground(
            image: Any = None,
            query: str = "",
            *,
            image_base64: str | None = None,
            point_mode: str = "manipulation",
        ) -> dict[str, Any]:
            img = image_base64 if image is None else image
            res = gateway.ground(img, query, mode=point_mode)
            extra = res.get("extra", {})
            size = extra.get("image_size")
            if size is None and isinstance(img, np.ndarray) and img.ndim >= 2:
                size = [int(img.shape[1]), int(img.shape[0])]
            return {
                "found": bool(res.get("found", False)),
                "point_xy": res.get("point_xy"),
                "image_size": size,
                "answer": res.get("raw_text") or None,
                "mode": extra.get("mode", point_mode),
            }

        def molmo_verify(
            image: Any = None,
            query: str | None = None,
            *,
            image_base64: str | None = None,
            point_xy: Any = None,
            isolated: bool = False,
        ) -> dict[str, Any]:
            img = image_base64 if image is None else image
            res = gateway.verify(img, query, point_xy=point_xy, isolated=isolated)
            ok = bool(res.get("match", False))
            ans = str(res.get("extra", {}).get("answer", res.get("reason", "")))
            return {
                "answer": ans,
                "verified": ok,
                "match": None if query is None else ok,
                "point_xy": res.get("point_xy"),
            }

        return {"molmo.ground": molmo_ground, "molmo.verify": molmo_verify}

    if isinstance(gateway, SegmenterGateway):

        def sam3_segment(
            image: Any = None,
            *,
            image_base64: str | None = None,
            text_prompt: str | None = None,
            point_xy: Any = None,
            box_xyxy: Any = None,
            min_score: float = 0.2,
        ) -> dict[str, Any]:
            img = image_base64 if image is None else image
            return gateway.segment(
                img,
                text_prompt=text_prompt,
                point_xy=point_xy,
                box_xyxy=box_xyxy,
                min_score=min_score,
            )

        def fast_perception_perceive(
            observation_id: str, frames: list[dict[str, Any]]
        ) -> dict[str, Any]:
            norm = [
                {
                    **({"camera_id": str(f["camera"])} if "camera" in f else {}),
                    **({"image": f["rgb"]} if "rgb" in f else {}),
                    **({"valid_depth": f["valid_depth"]} if "valid_depth" in f else {}),
                }
                for f in frames
            ]
            return gateway.perceive(observation_id, norm)

        return {
            "sam3.segment": sam3_segment,
            "fast_perception.perceive": fast_perception_perceive,
        }
    return {}


def attach_rpent_compat(gateway: Any) -> None:
    """Attach additive RPent ``POST /call`` glue route to an ``RpcRoleGateway``."""
    methods = _build_methods(gateway)

    def handle_call(req: Any) -> None:
        raw_ct = (
            (req.headers.get("Content-Type") or JSON_CONTENT_TYPE)
            .split(";", 1)[0]
            .strip()
            .lower()
        )
        codec_ct = _CT_MAP.get(raw_ct)
        if codec_ct is None:
            req.close_connection = True
            err = encode_payload(
                {"ok": False, "error": f"unsupported Content-Type: {raw_ct!r}"},
                JSON_CONTENT_TYPE,
            )
            req._send_bytes(415, JSON_CONTENT_TYPE, err)
            return

        def send(status: int, obj: dict[str, Any]) -> None:
            req._send_bytes(status, raw_ct, encode_payload(obj, codec_ct))

        try:
            n = int(req.headers.get("Content-Length", "0"))
            payload = decode_payload(req.rfile.read(n) if n > 0 else b"", codec_ct)
        except Exception as exc:
            return send(400, {"ok": False, "error": str(exc)})
        if not isinstance(payload, Mapping) or not isinstance(
            payload.get("method"), str
        ):
            return send(400, {"ok": False, "error": "missing string 'method'"})
        method = payload["method"]
        if method == "healthz":
            return send(
                200,
                {
                    "ok": True,
                    "result": {**req.server.health_payload(), "harness": "rpent"},
                },
            )
        if (fn := methods.get(method)) is None:
            return send(404, {"ok": False, "error": f"unknown RPC method {method!r}"})
        try:
            result = fn(*(payload.get("args") or ()), **(payload.get("kwargs") or {}))
        except (TypeError, ValueError) as exc:
            return send(400, {"ok": False, "error": str(exc)})
        except RpcError as exc:
            return send(exc.status_code or 500, {"ok": False, "error": str(exc)})
        except Exception as exc:
            return send(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        send(200, {"ok": True, "result": result})

    gateway.server.register_post_route("/call", handle_call)
