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

"""Unit tests for the minimal opt-in RPent ``POST /call`` glue harness."""

from __future__ import annotations

import base64
from contextlib import ExitStack
from typing import Any

import httpx
import msgpack
import numpy as np
import pytest

from ruainfer.cli.serve import build_parser as build_serve_parser
from ruainfer.client import GrounderClient, SegmenterClient
from ruainfer.core.config import ModelConfig
from ruainfer.core.errors import ConfigError, RpcError
from ruainfer.core.roles import ModelRole
from ruainfer.gateways import create_gateway
from ruainfer.harnesses import attach_harness, normalize_harness
from ruainfer.harnesses.rpent import RPENT_MSGPACK_CONTENT_TYPE
from ruainfer.media.image_io import encode_png_stdlib
from ruainfer.models import FastPerceptionAdapter, MolmoAdapter, Sam3Adapter
from ruainfer.utils.rpc import (
    JSON_CONTENT_TYPE,
    MSGPACK_CONTENT_TYPE,
    decode_payload,
    encode_payload,
)

CT_J, CT_M, CT_R = JSON_CONTENT_TYPE, MSGPACK_CONTENT_TYPE, RPENT_MSGPACK_CONTENT_TYPE


def _call(
    c: httpx.Client, method: str, kw: dict[str, Any] | None = None, ct: str = CT_R
) -> tuple[httpx.Response, Any]:
    cc = CT_M if ct == CT_R else CT_J
    body = encode_payload({"method": method, "args": [], "kwargs": kw or {}}, cc)
    r = c.post("/call", content=body, headers={"Content-Type": ct, "Accept": ct})
    return r, decode_payload(r.content, cc)


def test_harness_option_and_default_disabled() -> None:
    assert normalize_harness(None) is None and normalize_harness(" RPent ") == "rpent"
    with pytest.raises(ConfigError, match="unsupported harness"):
        normalize_harness("invalid")
    p = build_serve_parser()
    assert p.parse_args(["-c", "a.yaml", "--harness", "rpent"]).harness == "rpent"
    with pytest.raises(SystemExit):
        p.parse_args(["-c", "a.yaml", "--rpent"])

    cfg = ModelConfig(role=ModelRole.GROUNDER, model_id="allenai/Molmo2-8B", port=0)
    gw = create_gateway(
        MolmoAdapter(
            cfg, generate_fn=lambda *_a: '<points coords="1 1 500 500">m</points>'
        )
    )
    with gw, httpx.Client(base_url=gw.url, trust_env=False) as c:
        assert (
            c.post(
                "/call", content=b'{"method":"healthz"}', headers={"Content-Type": CT_J}
            ).status_code
            == 404
        )


@pytest.mark.parametrize("ct", [CT_J, CT_R])
def test_grounder_rpent_glue(ct: str) -> None:
    def gen(_img: object, prompt: str, _n: int, _s: bool) -> str:
        if "What product" in prompt or "What object" in prompt:
            return "ceramic mug"
        return (
            "Yes"
            if "Answer yes or no" in prompt
            else '<points coords="1 1 250 750">mug</points>'
        )

    gw = create_gateway(
        MolmoAdapter(
            ModelConfig(role=ModelRole.GROUNDER, model_id="m", port=0), generate_fn=gen
        )
    )
    attach_harness(gw, "rpent")
    rgb = np.zeros((40, 80, 3), dtype=np.uint8)
    b64 = base64.b64encode(encode_png_stdlib(rgb)).decode("ascii")
    mg, mv = "molmo" + ".ground", "molmo" + ".verify"

    with ExitStack() as st:
        st.enter_context(gw)
        hc = st.enter_context(httpx.Client(base_url=gw.url, trust_env=False))
        nc = st.enter_context(GrounderClient(gw.url, codec="msgpack"))
        assert nc.ground(rgb, "mug", mode="surface").point_xy == [20.0, 30.0]
        with pytest.raises(RpcError) as exc:
            nc.rpc.call(mg, image=rgb, query="mug")
        assert exc.value.status_code == 404

        assert _call(hc, "healthz", ct=ct)[1]["result"]["harness"] == "rpent"
        r, dec = _call(
            hc, mg, {"image": rgb, "query": "mug", "point_mode": "surface"}, ct=ct
        )
        assert r.status_code == 200 and dec["result"]["point_xy"] == [20.0, 30.0]
        assert _call(hc, mg, {"image_base64": b64, "query": "mug"}, ct=ct)[1]["result"][
            "point_xy"
        ] == [20.0, 30.0]
        v1 = _call(
            hc, mv, {"image": rgb, "query": "mug", "point_xy": [20.0, 30.0]}, ct=ct
        )[1]["result"]
        v2 = _call(hc, mv, {"image": rgb, "point_xy": [20.0, 30.0]}, ct=ct)[1]["result"]
        assert (
            v1["verified"]
            and v1["match"]
            and v2["match"] is None
            and v2["answer"] == "ceramic mug"
        )


def test_segmenter_sam3_and_fast_perception() -> None:
    seen: list[list[float] | None] = []
    ms, mfp = "sam3" + ".segment", "fast_perception" + ".perceive"

    def fake_seg(
        img: np.ndarray, _tp: Any = None, point_xy: Any = None, *_a: Any
    ) -> dict[str, Any]:
        seen.append(point_xy)
        m = np.zeros(img.shape[:2], dtype=bool)
        m[1:5, 2:6] = True
        return {
            "found": True,
            "score": 0.9,
            "box_xyxy": [2.0, 1.0, 6.0, 5.0],
            "mask": m,
            "mask_shape": list(m.shape),
        }

    gw_s = create_gateway(
        Sam3Adapter(
            ModelConfig(role=ModelRole.SEGMENTER, model_id="s", port=0),
            segment_fn=fake_seg,
        )
    )
    attach_harness(gw_s, "rpent")
    asym = np.zeros((60, 120, 3), dtype=np.uint8)

    with ExitStack() as st:
        st.enter_context(gw_s)
        hc = st.enter_context(httpx.Client(base_url=gw_s.url, trust_env=False))
        nc = st.enter_context(SegmenterClient(gw_s.url, codec="msgpack"))
        assert nc.segment(asym, point_xy=[100.0, 50.0]).found and seen[-1] == [
            100.0,
            50.0,
        ]

        r, dec = _call(hc, ms, {"image": asym, "point_xy": [100.0, 50.0]}, ct=CT_R)
        assert r.status_code == 200 and dec["ok"] and seen[-1] == [100.0, 50.0]
        assert (
            msgpack.unpackb(r.content, raw=False)["result"]["mask"]["__ndarray__"]
            is True
        )
        for bad_k in ("point", "point_rc"):
            rb, db = _call(hc, ms, {"image": asym, bad_k: [50.0, 100.0]}, ct=CT_R)
            assert rb.status_code == 400 and not db["ok"]
        r_js, d_js = _call(hc, ms, {"image": asym, "text_prompt": "b"}, ct=CT_J)
        assert r_js.status_code == 200 and d_js["result"]["mask"].shape == (60, 120)
        assert (
            hc.post("/call", content=b"{}", headers={"Content-Type": CT_M}).status_code
            == 415
        )

    def fake_fp(
        observation_id: str, items: list[tuple[np.ndarray, np.ndarray]]
    ) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
        return [
            [{"score": 0.9, "valid_mask": vd, "label": {"region_id": "r0"}}]
            for _r, vd in items
        ], {"n": len(items)}

    gw_f = create_gateway(
        FastPerceptionAdapter(
            ModelConfig(role=ModelRole.SEGMENTER, model_id="f", port=0),
            perceive_fn=fake_fp,
        )
    )
    attach_harness(gw_f, "rpent")
    rgb, vd = np.full((24, 32, 3), 120, dtype=np.uint8), np.zeros((24, 32), dtype=bool)
    vd[4:20, 8:20] = True
    with gw_f, httpx.Client(base_url=gw_f.url, trust_env=False) as hc:
        for ct in (CT_R, CT_J):
            r, dec = _call(
                hc,
                mfp,
                {
                    "observation_id": "o1",
                    "frames": [{"camera": "av", "rgb": rgb, "valid_depth": vd}],
                },
                ct=ct,
            )
            assert r.status_code == 200
            np.testing.assert_array_equal(
                dec["result"]["frames"][0][0]["valid_mask"], vd
            )
