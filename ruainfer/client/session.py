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

"""Control-plane clients for RUAInfer observation ring buffers and session abort/evict."""

from __future__ import annotations

import urllib.parse
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from ruainfer.utils.rpc.codec import (
    JSON_CONTENT_TYPE,
    MSGPACK_CONTENT_TYPE,
    ShmArena,
    ShmReaderCache,
    decode_payload,
    encode_payload,
    is_shm_available,
)
from ruainfer.utils.rpc.rpc import is_same_host_url


class _BaseControlClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 10.0,
        prefer_msgpack: bool = True,
        allow_shm: bool | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._timeout_s = float(timeout_s)
        self._same_host = is_same_host_url(self.base_url)
        self._prefer_msgpack = bool(prefer_msgpack)
        self._allow_shm = (
            (self._same_host and is_shm_available())
            if allow_shm is None
            else (bool(allow_shm) and is_shm_available())
        )
        self._shm_arena = ShmArena() if self._allow_shm else None
        self._shm_reader = ShmReaderCache()
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=self._timeout_s,
            trust_env=not self._same_host,
        )

    def _post(self, path: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        media_type = MSGPACK_CONTENT_TYPE if self._prefer_msgpack else JSON_CONTENT_TYPE
        body = encode_payload(
            dict(payload),
            content_type=media_type,
            shm_arena=self._shm_arena if media_type == MSGPACK_CONTENT_TYPE else None,
        )
        resp = self._client.post(
            path,
            content=body,
            headers={"Content-Type": media_type, "Accept": media_type},
        )
        resp.raise_for_status()
        decoded = decode_payload(
            resp.content,
            content_type=resp.headers.get("Content-Type", JSON_CONTENT_TYPE),
            shm_reader=self._shm_reader,
        )
        return dict(decoded) if isinstance(decoded, Mapping) else {"raw": decoded}

    def _get(
        self, path: str, params: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        accept = MSGPACK_CONTENT_TYPE if self._prefer_msgpack else JSON_CONTENT_TYPE
        resp = self._client.get(
            path, params=dict(params or {}), headers={"Accept": accept}
        )
        resp.raise_for_status()
        decoded = decode_payload(
            resp.content,
            content_type=resp.headers.get("Content-Type", JSON_CONTENT_TYPE),
            shm_reader=self._shm_reader,
        )
        return dict(decoded) if isinstance(decoded, Mapping) else {"raw": decoded}

    def close(self) -> None:
        """Close the underlying HTTP connection pool and release SHM rings."""
        self._client.close()
        self._shm_reader.close()
        if self._shm_arena is not None:
            self._shm_arena.close()
            self._shm_arena = None


class ObservationClient(_BaseControlClient):
    """Client for ``POST /v1/ruainfer/observations`` and temporal sliding windows."""

    def put(
        self,
        session_id: str,
        *,
        frames: Sequence[Any] | Mapping[str, Any],
        observation_id: str | None = None,
        seq: int | None = None,
        state: Mapping[str, Any] | None = None,
        timestamp_s: float | None = None,
        max_side: int | None = None,
    ) -> dict[str, Any]:
        """Upload camera frames once and receive reusable ``frame_ref`` handles."""
        payload: dict[str, Any] = {
            "session_id": session_id,
            "frames": frames,
        }
        if observation_id is not None:
            payload["observation_id"] = observation_id
        if seq is not None:
            payload["seq"] = int(seq)
        if state is not None:
            payload["state"] = dict(state)
        if timestamp_s is not None:
            payload["timestamp_s"] = float(timestamp_s)
        if max_side is not None:
            payload["max_side"] = int(max_side)
        return self._post("/v1/ruainfer/observations", payload)

    def get_window(
        self,
        session_id: str,
        *,
        length: int = 8,
        stride: int = 1,
        camera: str | None = None,
        target_fps: float | None = None,
        include_frames: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch chronological observation history window from ``session_id``."""
        sid_q = urllib.parse.quote(session_id, safe="")
        params: dict[str, Any] = {
            "length": int(length),
            "stride": int(stride),
            "include_frames": "1" if include_frames else "0",
        }
        if camera is not None:
            params["camera"] = camera
        if target_fps is not None:
            params["target_fps"] = float(target_fps)
        data = self._get(f"/v1/ruainfer/observations/{sid_q}/window", params=params)
        return list(data.get("window", []))


class SessionControlClient(_BaseControlClient):
    """Client for session-level request abort and KV/observation eviction."""

    def abort(
        self,
        session_id: str,
        *,
        role: str | None = None,
        request_id: str | None = None,
        supersede_group: str | None = None,
        reason: str = "client_abort",
    ) -> dict[str, Any]:
        """Abort matching active requests across role gateways."""
        sid_q = urllib.parse.quote(session_id, safe="")
        payload: dict[str, Any] = {"reason": reason}
        if role is not None:
            payload["role"] = role
        if request_id is not None:
            payload["request_id"] = request_id
        if supersede_group is not None:
            payload["supersede_group"] = supersede_group
        return self._post(f"/v1/ruainfer/sessions/{sid_q}/abort", payload)

    def evict(
        self,
        session_id: str,
        *,
        episode_id: str | None = None,
        turn: int | None = None,
        mode: str = "whole_round",
        keep_latest: int = 0,
    ) -> dict[str, Any]:
        """Evict planner/observer KV cache and session observation buffers."""
        sid_q = urllib.parse.quote(session_id, safe="")
        payload: dict[str, Any] = {"mode": mode, "keep_latest": int(keep_latest)}
        if episode_id is not None:
            payload["episode_id"] = episode_id
        if turn is not None:
            payload["turn"] = int(turn)
        return self._post(f"/v1/ruainfer/sessions/{sid_q}/evict", payload)
