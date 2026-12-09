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

"""Pure role-based RPC client wrappers over ``ruainfer.protocol.RpcClient``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np

from ruainfer.protocol.schemas import (
    ActionPrediction,
    AMModelMeta,
    CustomResult,
    GroundResult,
    PerceiveFrame,
    PerceiveResult,
    SegmentResult,
    VerifyResult,
)
from ruainfer.utils.rpc.rpc import DEFAULT_TIMEOUT_S, RpcClient


def _normalize_xy(point_xy: Sequence[float]) -> list[float]:
    if len(point_xy) != 2:
        raise ValueError(f"point_xy must have 2 elements [x, y], got {point_xy!r}")
    return [float(point_xy[0]), float(point_xy[1])]


def _normalize_xyxy(box_xyxy: Sequence[float]) -> list[float]:
    if len(box_xyxy) != 4:
        raise ValueError(
            f"box_xyxy must have 4 elements [x1, y1, x2, y2], got {box_xyxy!r}"
        )
    return [
        float(box_xyxy[0]),
        float(box_xyxy[1]),
        float(box_xyxy[2]),
        float(box_xyxy[3]),
    ]


class _BaseRoleClient:
    """Base wrapper around ``RpcClient`` for a single role endpoint."""

    def __init__(
        self,
        url_or_client: str | RpcClient,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        codec: Literal["auto", "msgpack", "json"] = "auto",
        enable_shm: bool | None = None,
    ) -> None:
        if isinstance(url_or_client, RpcClient):
            self._rpc = url_or_client
            self._owns_rpc = False
        else:
            self._rpc = RpcClient(
                url_or_client,
                timeout_s=timeout_s,
                codec=codec,
                enable_shm=enable_shm,
            )
            self._owns_rpc = True

    @property
    def rpc(self) -> RpcClient:
        """Return the underlying ``RpcClient`` instance."""
        return self._rpc

    def health(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Query endpoint health."""
        return self._rpc.health(timeout_s=timeout_s)

    def close(self) -> None:
        """Close the underlying RPC transport if owned by this wrapper."""
        if self._owns_rpc:
            self._rpc.close()

    def __enter__(self) -> _BaseRoleClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class GrounderClient(_BaseRoleClient):
    """Client for the ``grounder`` role (``grounder.*``)."""

    def describe(self) -> dict[str, Any]:
        """Return grounder role metadata and capabilities."""
        result = self._rpc.call("grounder.describe")
        return dict(result) if isinstance(result, Mapping) else {"raw": result}

    def ground(
        self,
        image: np.ndarray | bytes | str | None = None,
        query: str = "",
        *,
        mode: str = "manipulation",
        frame_ref: str | None = None,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> GroundResult:
        """Locate ``query`` in ``image`` or ``frame_ref`` using ``[x, y]`` pixels."""
        if frame_ref is not None:
            kwargs["frame_ref"] = frame_ref
        res = self._rpc.call(
            "grounder.ground",
            timeout_s=timeout_s,
            image=image,
            query=query,
            mode=mode,
            **kwargs,
        )
        return res if isinstance(res, GroundResult) else GroundResult.from_dict(res)

    def verify(
        self,
        image: np.ndarray | bytes | str | None = None,
        query: str = "",
        point_xy: Sequence[float] = (),
        *,
        frame_ref: str | None = None,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> VerifyResult:
        """Verify whether ``point_xy = [x, y]`` matches ``query`` in ``image`` or ``frame_ref``."""
        if frame_ref is not None:
            kwargs["frame_ref"] = frame_ref
        res = self._rpc.call(
            "grounder.verify",
            timeout_s=timeout_s,
            image=image,
            query=query,
            point_xy=_normalize_xy(point_xy),
            **kwargs,
        )
        return res if isinstance(res, VerifyResult) else VerifyResult.from_dict(res)


class SegmenterClient(_BaseRoleClient):
    """Client for the ``segmenter`` role (``segmenter.*``)."""

    def describe(self) -> dict[str, Any]:
        """Return segmenter role metadata and capabilities."""
        result = self._rpc.call("segmenter.describe")
        return dict(result) if isinstance(result, Mapping) else {"raw": result}

    def perceive(
        self,
        observation_id: str,
        frames: Sequence[PerceiveFrame | Mapping[str, Any]],
        *,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> PerceiveResult:
        """Run multi-frame perception/proposal/matching for an observation."""
        serialized_frames = [
            frame.to_dict() if isinstance(frame, PerceiveFrame) else dict(frame)
            for frame in frames
        ]
        res = self._rpc.call(
            "segmenter.perceive",
            timeout_s=timeout_s,
            observation_id=observation_id,
            frames=serialized_frames,
            **kwargs,
        )
        return res if isinstance(res, PerceiveResult) else PerceiveResult.from_dict(res)

    def segment(
        self,
        image: np.ndarray | bytes | str | None = None,
        *,
        text_prompt: str | None = None,
        point_xy: Sequence[float] | None = None,
        box_xyxy: Sequence[float] | None = None,
        min_score: float = 0.2,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> SegmentResult:
        """Segment objects by text prompt, ``point_xy = [x, y]``, or ``box_xyxy``."""
        call_kwargs: dict[str, Any] = {
            "image": image,
            "text_prompt": text_prompt,
            "point_xy": _normalize_xy(point_xy) if point_xy is not None else None,
            "min_score": float(min_score),
            **kwargs,
        }
        if box_xyxy is not None:
            call_kwargs["box_xyxy"] = _normalize_xyxy(box_xyxy)
        res = self._rpc.call("segmenter.segment", timeout_s=timeout_s, **call_kwargs)
        return res if isinstance(res, SegmentResult) else SegmentResult.from_dict(res)


class AMActorClient(_BaseRoleClient):
    """Client for the reserved ``am_actor`` role (``am_actor.*``)."""

    def describe(self) -> AMModelMeta:
        """Return action model metadata."""
        res = self._rpc.call("am_actor.describe")
        return res if isinstance(res, AMModelMeta) else AMModelMeta.from_dict(res)

    def act(
        self,
        observation: Mapping[str, Any],
        instruction: str = "",
        *,
        session_id: str | None = None,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> ActionPrediction:
        """Predict an action chunk given current observation and instruction."""
        res = self._rpc.call(
            "am_actor.act",
            timeout_s=timeout_s,
            observation=dict(observation),
            instruction=instruction,
            session_id=session_id,
            **kwargs,
        )
        return (
            res
            if isinstance(res, ActionPrediction)
            else ActionPrediction.from_dict(res)
        )

    def reset(
        self,
        *,
        session_id: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Reset stateful action-model session buffers."""
        res = self._rpc.call(
            "am_actor.reset", timeout_s=timeout_s, session_id=session_id
        )
        return dict(res) if isinstance(res, Mapping) else {"ok": bool(res)}


class CustomRoleClient(_BaseRoleClient):
    """Client for the reserved ``custom`` role (``custom.*``)."""

    def describe(self) -> dict[str, Any]:
        """Return custom role metadata and supported actions."""
        result = self._rpc.call("custom.describe")
        return dict(result) if isinstance(result, Mapping) else {"raw": result}

    def invoke(
        self,
        action: str,
        payload: Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> CustomResult:
        """Invoke a custom action on the role endpoint."""
        res = self._rpc.call(
            "custom.invoke",
            timeout_s=timeout_s,
            action=action,
            payload=dict(payload) if payload is not None else {},
            **kwargs,
        )
        return res if isinstance(res, CustomResult) else CustomResult.from_dict(res)
