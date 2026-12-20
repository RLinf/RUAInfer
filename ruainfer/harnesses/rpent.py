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

"""Minimal opt-in RPent ``POST /call`` compatibility layer (no ``/dev/shm``)."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from ruainfer.core.errors import RpcError
from ruainfer.media.image_io import encode_png_stdlib
from ruainfer.utils.rpc.codec import (
    JSON_CONTENT_TYPE,
    MSGPACK_CONTENT_TYPE,
    decode_payload,
    encode_payload,
)

_RPENT_MSGPACK_CT = "application/vnd.rpent.msgpack.v1"
_CT_MAP = {
    _RPENT_MSGPACK_CT: MSGPACK_CONTENT_TYPE,
    JSON_CONTENT_TYPE: JSON_CONTENT_TYPE,
}


def _restore_rpent_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        if "__npscalar__" in value and "dtype" in value:
            return np.dtype(str(value["dtype"])).type(value["__npscalar__"]).item()
        return {k: _restore_rpent_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_restore_rpent_value(v) for v in value]
    return value


class _RpentJsonEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            arr = np.ascontiguousarray(obj)
            return {
                "__ndarray__": base64.b64encode(arr.tobytes()).decode("ascii"),
                "dtype": str(arr.dtype),
                "shape": list(arr.shape),
            }
        if isinstance(obj, (bytes, bytearray, memoryview)):
            return {
                "__bytes__": True,
                "data": base64.b64encode(bytes(obj)).decode("ascii"),
            }
        if isinstance(obj, np.generic):
            item = obj.item()
            return (
                {"__npscalar__": item, "dtype": str(obj.dtype)}
                if obj.dtype.kind in "biuf"
                else item
            )
        return super().default(obj)


def _encode_rpent_response(obj: dict[str, Any], codec_ct: str) -> bytes:
    if codec_ct == MSGPACK_CONTENT_TYPE:
        return encode_payload(obj, MSGPACK_CONTENT_TYPE, shm_arena=None)
    return json.dumps(obj, cls=_RpentJsonEncoder).encode("utf-8")


def _mask_to_png_b64(mask: np.ndarray) -> str:
    arr = np.asarray(mask, dtype=bool)
    rgb = np.repeat((arr.astype(np.uint8) * 255)[..., None], 3, axis=2)
    return base64.b64encode(encode_png_stdlib(rgb)).decode("ascii")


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
            return {
                "found": bool(res.get("found", False)),
                "point_xy": res.get("point_xy"),
                "image_size": extra.get("image_size"),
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
        adapter_name = getattr(getattr(gateway, "adapter", None), "adapter_name", "")
        if adapter_name == "sam3":

            def sam3_segment(
                image: Any = None,
                *,
                image_base64: str | None = None,
                text_prompt: str | None = None,
                point: Any = None,
                point_xy: Any = None,
                box_xyxy: Any = None,
                min_score: float = 0.2,
            ) -> dict[str, Any]:
                if point_xy is None and point is not None:
                    if not isinstance(point, (list, tuple)) or len(point) != 2:
                        raise ValueError("point must be [row, col]")
                    point_xy = [float(point[1]), float(point[0])]
                img = image_base64 if image is None else image
                res = gateway.segment(
                    img,
                    text_prompt=text_prompt,
                    point_xy=point_xy,
                    box_xyxy=box_xyxy,
                    min_score=min_score,
                )
                out = {k: v for k, v in res.items() if k != "masks"}
                out["box"] = res.get("box_xyxy")
                mask_2d = out.get("mask")
                if (
                    image is None
                    and image_base64 is not None
                    and out.get("found")
                    and mask_2d is not None
                ):
                    out["mask_png_base64"] = _mask_to_png_b64(mask_2d)
                    out.pop("mask", None)
                return out

            return {"sam3.segment": sam3_segment}

        if adapter_name == "fast_perception":

            def fast_perception_perceive(
                observation_id: str, frames: list[dict[str, Any]]
            ) -> dict[str, Any]:
                if not isinstance(frames, list) or not all(
                    isinstance(f, Mapping) for f in frames
                ):
                    raise ValueError("frames must be a list of mappings")
                res = gateway.perceive(observation_id, frames)
                return {k: v for k, v in res.items() if k != "masks"}

            return {"fast_perception.perceive": fast_perception_perceive}

    return {}


def attach_rpent_compat(gateway: Any) -> None:
    """Attach additive RPent ``POST /call`` route (msgpack/JSON only, no SHM)."""
    methods = _build_methods(gateway)
    if not methods:
        return

    def handle_call(req: Any) -> None:
        raw_ct = (
            (req.headers.get("Content-Type") or JSON_CONTENT_TYPE)
            .split(";", 1)[0]
            .strip()
            .lower()
        )
        codec_ct = _CT_MAP.get(raw_ct)
        if codec_ct is None:
            content_len, err = req.parse_content_length()
            if err is None and content_len:
                req.drain_body(content_len)
            err_body = _encode_rpent_response(
                {"ok": False, "error": f"unsupported Content-Type: {raw_ct!r}"},
                JSON_CONTENT_TYPE,
            )
            req.send_response_bytes(415, JSON_CONTENT_TYPE, err_body, close=True)
            return

        def send(status: int, obj: dict[str, Any], *, close: bool = False) -> None:
            req.send_response_bytes(
                status, raw_ct, _encode_rpent_response(obj, codec_ct), close=close
            )

        raw_body, body_err = req.read_validated_body()
        if body_err is not None or raw_body is None:
            err_status, err_msg = body_err or (400, "invalid request body")
            return send(err_status, {"ok": False, "error": err_msg}, close=True)

        try:
            payload = _restore_rpent_value(
                decode_payload(raw_body, codec_ct, allow_shm=False)
            )
        except Exception as exc:
            return send(400, {"ok": False, "error": str(exc)})

        if not isinstance(payload, Mapping) or not isinstance(
            payload.get("method"), str
        ):
            return send(400, {"ok": False, "error": "missing string 'method'"})
        raw_args = payload.get("args")
        raw_kwargs = payload.get("kwargs")
        args = () if raw_args is None else raw_args
        kwargs = {} if raw_kwargs is None else raw_kwargs
        if not isinstance(args, (list, tuple)) or not isinstance(kwargs, Mapping):
            return send(
                400,
                {
                    "ok": False,
                    "error": "'args' must be a list and 'kwargs' must be a mapping",
                },
            )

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
            result = fn(*args, **kwargs)
        except (TypeError, ValueError) as exc:
            return send(400, {"ok": False, "error": str(exc)})
        except RpcError as exc:
            return send(exc.status_code or 500, {"ok": False, "error": str(exc)})
        except Exception as exc:
            return send(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        send(200, {"ok": True, "result": result})

    gateway.server.register_post_route("/call", handle_call)
