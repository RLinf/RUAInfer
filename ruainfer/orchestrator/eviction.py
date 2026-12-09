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

"""Whole-round context and KV-cache eviction coordinator."""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from typing import Any

import httpx


def trigger_http_evict(
    endpoint_url: str,
    *,
    episode_id: str | None = None,
    turn: int | None = None,
    mode: str = "whole_round",
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Send best-effort ``POST /v1/ruainfer/evict`` to an OpenAI HTTP role endpoint."""
    payload = {"episode_id": episode_id, "turn": turn, "mode": mode}
    url = f"{endpoint_url.rstrip('/')}/v1/ruainfer/evict"
    with httpx.Client(timeout=timeout_s, trust_env=False) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return dict(data) if isinstance(data, Mapping) else {"ok": True}


class EvictionCoordinator:
    """Track per-episode turn evictions and forward signals to role endpoints."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []

    def record(
        self,
        *,
        role: str,
        episode_id: str | None = None,
        turn: int | None = None,
        mode: str = "whole_round",
        dropped_items: int = 0,
    ) -> dict[str, Any]:
        """Record an eviction event locally."""
        entry = {
            "ok": True,
            "role": role,
            "episode_id": episode_id,
            "turn": turn,
            "mode": mode,
            "dropped_items": int(dropped_items),
            "timestamp": time.time(),
        }
        with self._lock:
            self._events.append(entry)
        return entry

    def evict_endpoint(
        self,
        role: str,
        endpoint_url: str,
        *,
        episode_id: str | None = None,
        turn: int | None = None,
        mode: str = "whole_round",
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        """Forward an eviction signal to a remote role gateway and log the outcome."""
        try:
            res = trigger_http_evict(
                endpoint_url,
                episode_id=episode_id,
                turn=turn,
                mode=mode,
                timeout_s=timeout_s,
            )
            with self._lock:
                self._events.append({"role": role, **res})
            return res
        except Exception as exc:
            entry = {
                "ok": False,
                "role": role,
                "episode_id": episode_id,
                "turn": turn,
                "mode": mode,
                "error": str(exc),
            }
            with self._lock:
                self._events.append(entry)
            return entry

    def history(self) -> list[dict[str, Any]]:
        """Return a snapshot of recorded eviction events."""
        with self._lock:
            return [dict(item) for item in self._events]
