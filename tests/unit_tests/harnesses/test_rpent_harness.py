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

"""Unit tests for the opt-in RPent ``POST /call`` compatibility layer."""

from __future__ import annotations

import base64
import json
import socket
import urllib.error
import urllib.request
from typing import Any

import msgpack
import numpy as np
import pytest

from ruainfer.config.loader import load_config
from ruainfer.core.config import ModelConfig
from ruainfer.core.errors import ConfigError
from ruainfer.core.roles import ModelRole
from ruainfer.gateways.am_actor import AMActorGateway
from ruainfer.gateways.grounder import GrounderGateway
from ruainfer.gateways.segmenter import SegmenterGateway
from ruainfer.harnesses import attach_harness, normalize_harness
from ruainfer.harnesses.rpent import _RPENT_MSGPACK_CT
from ruainfer.media.image_io import encode_png_stdlib
from ruainfer.orchestrator.launcher import StackLauncher
from ruainfer.utils.rpc.codec import JSON_CONTENT_TYPE, decode_payload
from ruainfer.utils.rpc.rpc import MAX_BODY_BYTES, _RpcHttpRequestHandler


class _FakeGrounderAdapter:
    role = ModelRole.GROUNDER
    adapter_name = "molmo"

    def __init__(self) -> None:
        self.config = ModelConfig(
            role=self.role, model_id="mock", adapter="molmo", host="127.0.0.1", port=0
        )

    def describe(self) -> dict[str, Any]:
        return {"adapter": "molmo"}

    def health(self) -> dict[str, Any]:
        return {"status": "ok"}

    def ground(self, image: Any, query: str, **kwargs: Any) -> dict[str, Any]:
        arr = (
            image if isinstance(image, np.ndarray) else np.zeros((10, 20, 3), np.uint8)
        )
        return {
            "found": True,
            "point_xy": [12.0, 4.0],
            "image_size": [int(arr.shape[1]), int(arr.shape[0])],
            "raw_text": f"ok:{query}",
            "mode": kwargs.get("mode", "manipulation"),
        }

    def verify(
        self, image: Any, query: str | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        return {"match": True, "answer": "yes", "point_xy": kwargs.get("point_xy")}


class _FakeSegmenterAdapter:
    role = ModelRole.SEGMENTER

    def __init__(self, adapter_name: str) -> None:
        self.adapter_name = adapter_name
        self.config = ModelConfig(
            role=self.role,
            model_id="mock",
            adapter=adapter_name,
            host="127.0.0.1",
            port=0,
        )
        self.last_frames: list[dict[str, Any]] | None = None
        self.last_segment_kwargs: dict[str, Any] | None = None

    def describe(self) -> dict[str, Any]:
        return {"adapter": self.adapter_name}

    def segment(self, image: Any, **kwargs: Any) -> dict[str, Any]:
        self.last_segment_kwargs = dict(kwargs)
        mask = np.zeros((6, 8), dtype=bool)
        mask[1:4, 2:6] = True
        return {
            "found": True,
            "mask": mask,
            "score": 0.9,
            "box_xyxy": [2.0, 1.0, 6.0, 4.0],
        }

    def perceive(
        self, observation_id: str, frames: list[dict[str, Any]], **kwargs: Any
    ) -> dict[str, Any]:
        self.last_frames = frames
        mask = np.ones((4, 4), dtype=bool)
        return {
            "frames": [
                [
                    {
                        "score": 0.85,
                        "valid_mask": mask,
                        "box_xyxy": [0.0, 0.0, 3.0, 3.0],
                        "label": {"category": "cup"},
                    }
                ]
                for _ in frames
            ]
        }


class _FakeAMActorAdapter:
    role = ModelRole.AM_ACTOR
    adapter_name = "mock_am"

    def __init__(self) -> None:
        self.config = ModelConfig(
            role=self.role, model_id="mock", adapter="mock_am", host="127.0.0.1", port=0
        )

    def describe(self) -> dict[str, Any]:
        return {"adapter": "mock_am"}


def _raw_post(url: str, body: bytes, content_type: str) -> tuple[int, str, bytes, str]:
    req = urllib.request.Request(
        f"{url}/call",
        data=body,
        headers={"Content-Type": content_type},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return (
                resp.status,
                resp.headers.get("Content-Type", ""),
                resp.read(),
                resp.headers.get("Connection", ""),
            )
    except urllib.error.HTTPError as exc:
        return (
            exc.code,
            exc.headers.get("Content-Type", "") if exc.headers else "",
            exc.read(),
            exc.headers.get("Connection", "") if exc.headers else "",
        )


def _rpent_msgpack_encode(payload: dict[str, Any]) -> bytes:
    def _default(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            arr = np.ascontiguousarray(obj)
            return {
                "__ndarray__": True,
                "dtype": str(arr.dtype),
                "shape": list(arr.shape),
                "data": arr.tobytes(),
            }
        if isinstance(obj, np.generic):
            return {"__npscalar__": obj.item(), "dtype": str(obj.dtype)}
        raise TypeError(type(obj))

    return bytes(msgpack.packb(payload, use_bin_type=True, default=_default))


def test_normalize_harness_validation() -> None:
    assert normalize_harness(None) is None
    assert normalize_harness("  RPENT ") == "rpent"
    with pytest.raises(ConfigError, match="unsupported harness"):
        normalize_harness("unknown")


def test_grounder_compat_msgpack_and_3key_json_roundtrip() -> None:
    assert _RpcHttpRequestHandler.disable_nagle_algorithm is True
    gw = GrounderGateway(_FakeGrounderAdapter(), enable_shm_responses=False)
    attach_harness(gw, "rpent")
    img = np.zeros((10, 20, 3), dtype=np.uint8)
    with gw:
        # Tier 1 msgpack with RPent __npscalar__
        body = _rpent_msgpack_encode(
            {
                "method": "molmo.ground",
                "args": [],
                "kwargs": {"image": img, "query": "cup"},
            }
        )
        status, ctype, raw, _ = _raw_post(gw.url, body, _RPENT_MSGPACK_CT)
        assert status == 200 and ctype == _RPENT_MSGPACK_CT
        res = msgpack.unpackb(raw, raw=False)
        assert res["ok"] is True
        assert res["result"]["point_xy"] == [12.0, 4.0]
        assert res["result"]["image_size"] == [20, 10]

        # Tier 2 RPent 3-key JSON __ndarray__
        jbody = json.dumps(
            {
                "method": "molmo.verify",
                "args": [],
                "kwargs": {
                    "image": {
                        "__ndarray__": base64.b64encode(img.tobytes()).decode("ascii"),
                        "dtype": "uint8",
                        "shape": [10, 20, 3],
                    },
                    "query": "cup",
                },
            }
        ).encode("utf-8")
        status, ctype, raw, _ = _raw_post(gw.url, jbody, JSON_CONTENT_TYPE)
        assert status == 200 and ctype == JSON_CONTENT_TYPE
        jres = json.loads(raw.decode("utf-8"))
        assert jres["ok"] is True and jres["result"]["verified"] is True

        # healthz advertises harness
        hbody = _rpent_msgpack_encode({"method": "healthz", "args": [], "kwargs": {}})
        status, _, raw, _ = _raw_post(gw.url, hbody, _RPENT_MSGPACK_CT)
        assert status == 200
        assert msgpack.unpackb(raw, raw=False)["result"]["harness"] == "rpent"


def test_segmenter_adapter_isolation_no_duplicate_masks_and_camera_zero() -> None:
    sam3_adapter = _FakeSegmenterAdapter("sam3")
    sam3_gw = SegmenterGateway(sam3_adapter, enable_shm_responses=False)
    attach_harness(sam3_gw, "rpent")
    img_bytes = encode_png_stdlib(np.zeros((6, 8, 3), dtype=np.uint8))
    img_b64 = base64.b64encode(img_bytes).decode("ascii")

    with sam3_gw:
        # Cross-adapter method must 404
        body = _rpent_msgpack_encode(
            {"method": "fast_perception.perceive", "args": ["obs", []], "kwargs": {}}
        )
        status, _, _, _ = _raw_post(sam3_gw.url, body, _RPENT_MSGPACK_CT)
        assert status == 404

        # Real RPent Sam3Client wire payload: image_base64 + point [row, col] + __npscalar__ min_score
        body = _rpent_msgpack_encode(
            {
                "method": "sam3.segment",
                "args": [],
                "kwargs": {
                    "image_base64": img_b64,
                    "point": [np.int64(2), np.int64(5)],
                    "min_score": np.float32(0.35),
                },
            }
        )
        status, _, raw, _ = _raw_post(sam3_gw.url, body, _RPENT_MSGPACK_CT)
        assert status == 200
        res = msgpack.unpackb(raw, raw=False)["result"]
        assert res["found"] is True
        assert "masks" not in res
        assert "mask" not in res
        assert isinstance(res["mask_png_base64"], str)
        assert res["box"] == [2.0, 1.0, 6.0, 4.0]
        assert sam3_adapter.last_segment_kwargs is not None
        assert sam3_adapter.last_segment_kwargs["point_xy"] == [5.0, 2.0]
        assert sam3_adapter.last_segment_kwargs["min_score"] == pytest.approx(0.35)

    fp_adapter = _FakeSegmenterAdapter("fast_perception")
    fp_gw = SegmenterGateway(fp_adapter, enable_shm_responses=False)
    attach_harness(fp_gw, "rpent")
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    depth = np.ones((4, 4), dtype=np.float32)

    with fp_gw:
        body = _rpent_msgpack_encode(
            {"method": "sam3.segment", "args": [], "kwargs": {"text_prompt": "cup"}}
        )
        status, _, _, _ = _raw_post(fp_gw.url, body, _RPENT_MSGPACK_CT)
        assert status == 404

        body = _rpent_msgpack_encode(
            {
                "method": "fast_perception.perceive",
                "args": [
                    "obs-1",
                    [{"camera_id": 0, "image": rgb, "depth": depth}],
                ],
                "kwargs": {},
            }
        )
        status, _, raw, _ = _raw_post(fp_gw.url, body, _RPENT_MSGPACK_CT)
        assert status == 200
        res = msgpack.unpackb(raw, raw=False)["result"]
        assert "masks" not in res
        assert res["camera_ids"] == ["0"]
        assert fp_adapter.last_frames is not None
        assert fp_adapter.last_frames[0]["camera"] == "0"
        assert "valid_depth" in fp_adapter.last_frames[0]


def test_security_shm_disabled_http_validation_and_am_actor_skipped() -> None:
    am_gw = AMActorGateway(_FakeAMActorAdapter(), enable_shm_responses=False)
    attach_harness(am_gw, "rpent")
    with am_gw:
        status, _, _, _ = _raw_post(
            am_gw.url,
            _rpent_msgpack_encode({"method": "healthz", "args": [], "kwargs": {}}),
            _RPENT_MSGPACK_CT,
        )
        assert status == 404

    gw = GrounderGateway(_FakeGrounderAdapter(), enable_shm_responses=False)
    attach_harness(gw, "rpent")
    with gw:
        # __shm__ reference must be rejected on /call with 400
        shm_body = _rpent_msgpack_encode(
            {
                "method": "molmo.ground",
                "args": [],
                "kwargs": {
                    "image": {
                        "__shm__": True,
                        "name": "secret.bin",
                        "dtype": "uint8",
                        "shape": [16],
                        "offset": 0,
                    },
                    "query": "cup",
                },
            }
        )
        status, _, raw, _ = _raw_post(gw.url, shm_body, _RPENT_MSGPACK_CT)
        assert status == 400
        assert "disabled" in msgpack.unpackb(raw, raw=False)["error"]

        # args="abc" must be rejected as 400, not unpacked character-by-character
        bad_args = _rpent_msgpack_encode(
            {"method": "molmo.ground", "args": "abc", "kwargs": {}}
        )
        status, _, _, _ = _raw_post(gw.url, bad_args, _RPENT_MSGPACK_CT)
        assert status == 400

        # Unsupported Content-Type drains body and returns 415 + Connection: close
        status, _, _, conn = _raw_post(gw.url, b"x" * (512 * 1024), "text/plain")
        assert status == 415 and conn.lower() == "close"

        # Negative, chunked, and oversized Content-Length return 400/413 + Connection: close
        port = gw.server.port
        for header_line, expect_code in (
            ("Content-Length: -1", b"400"),
            ("Transfer-Encoding: chunked", b"400"),
            (f"Content-Length: {MAX_BODY_BYTES + 1}", b"413"),
        ):
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
                sock.sendall(
                    f"POST /call HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    f"Content-Type: application/json\r\n{header_line}\r\n\r\n".encode()
                )
                head = sock.recv(4096)
            assert expect_code in head.splitlines()[0]
            assert b"connection: close" in head.lower()

    # Codec-level allow_shm=False check
    with pytest.raises(Exception, match="disabled"):
        decode_payload(
            json.dumps(
                {
                    "__shm__": True,
                    "name": "x.bin",
                    "dtype": "uint8",
                    "shape": [4],
                    "offset": 0,
                }
            ).encode("utf-8"),
            JSON_CONTENT_TYPE,
            allow_shm=False,
        )


def test_launcher_dry_run_includes_harness_and_validates_early() -> None:
    cfg = load_config("configs/lento/b300_1gpu.yaml")
    with pytest.raises(ConfigError, match="unsupported harness"):
        StackLauncher(cfg, harness="nope")
    launcher = StackLauncher(cfg, harness="rpent", persist_state=False)
    plan = launcher.build_plan(run_preflight=False)
    rw_eps = [ep for ep in plan["endpoints"].values() if ep["backend"] == "role_worker"]
    assert rw_eps
    for ep in rw_eps:
        assert "--harness" in ep["argv"]
        idx = ep["argv"].index("--harness")
        assert ep["argv"][idx + 1] == "rpent"
