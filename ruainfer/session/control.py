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

"""Session-scoped request abort and stale-observation superseding control."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class InFlightRequest:
    """Tracked in-flight gateway request eligible for abort or stale superseding."""

    request_id: str
    session_id: str
    role: str
    supersede_group: str | None = None
    seq: int | None = None
    started_at: float = field(default_factory=time.time)
    cancelled: threading.Event = field(default_factory=threading.Event)
    abort_callback: Callable[[], None] | None = None

    def trigger_abort(self) -> None:
        """Signal cancellation event and execute optional upstream abort hook."""
        self.cancelled.set()
        if self.abort_callback is not None:
            try:
                self.abort_callback()
            except Exception:
                pass


class SessionControlManager:
    """Tracks in-flight requests and enforces ``supersede_group`` stale-dropping."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inflight: dict[str, InFlightRequest] = {}
        self._latest_seq: dict[tuple[str, str], int] = {}
        self._aborted_total = 0
        self._stale_dropped_total = 0
        self._superseded_inflight_total = 0

    def begin_request(
        self,
        *,
        session_id: str,
        role: str,
        request_id: str | None = None,
        supersede_group: str | None = None,
        seq: int | None = None,
        abort_callback: Callable[[], None] | None = None,
    ) -> tuple[InFlightRequest | None, dict[str, Any] | None]:
        """Register an in-flight request or reject stale superseded work."""
        sid = str(session_id or "default")
        req_id = str(request_id or f"req_{uuid.uuid4().hex[:12]}")
        group = str(supersede_group) if supersede_group else None
        seq_int = int(seq) if seq is not None else None
        callbacks_to_fire: list[InFlightRequest] = []

        with self._lock:
            if group is not None and seq_int is not None:
                key = (sid, group)
                prev_seq = self._latest_seq.get(key)
                if prev_seq is not None and seq_int < prev_seq:
                    self._stale_dropped_total += 1
                    return None, {
                        "status": "stale_dropped",
                        "reason": "superseded_before_start",
                        "session_id": sid,
                        "supersede_group": group,
                        "seq": seq_int,
                        "latest_seq": prev_seq,
                    }
                if prev_seq is None or seq_int > prev_seq:
                    self._latest_seq[key] = seq_int
                    for existing in list(self._inflight.values()):
                        if (
                            existing.session_id == sid
                            and existing.supersede_group == group
                            and (existing.seq is None or existing.seq < seq_int)
                        ):
                            callbacks_to_fire.append(existing)
                            self._inflight.pop(existing.request_id, None)
                            self._superseded_inflight_total += 1
                            self._aborted_total += 1

            req = InFlightRequest(
                request_id=req_id,
                session_id=sid,
                role=str(role),
                supersede_group=group,
                seq=seq_int,
                abort_callback=abort_callback,
            )
            self._inflight[req_id] = req

        for old in callbacks_to_fire:
            old.trigger_abort()
        return req, None

    def finish_request(self, request_id: str) -> None:
        """Remove ``request_id`` from active tracking once complete."""
        with self._lock:
            self._inflight.pop(request_id, None)

    def abort(
        self,
        *,
        session_id: str | None = None,
        role: str | None = None,
        request_id: str | None = None,
        supersede_group: str | None = None,
        reason: str = "client_abort",
    ) -> dict[str, Any]:
        """Abort matching in-flight requests and invoke their abort callbacks."""
        matched: list[InFlightRequest] = []
        with self._lock:
            for req_id, req in list(self._inflight.items()):
                if request_id is not None and req_id != request_id:
                    continue
                if session_id is not None and req.session_id != session_id:
                    continue
                if role is not None and req.role != role:
                    continue
                if (
                    supersede_group is not None
                    and req.supersede_group != supersede_group
                ):
                    continue
                matched.append(self._inflight.pop(req_id))
            self._aborted_total += len(matched)

        for req in matched:
            req.trigger_abort()
        return {
            "ok": True,
            "reason": reason,
            "aborted_count": len(matched),
            "aborted_request_ids": [req.request_id for req in matched],
        }

    def clear_session(self, session_id: str) -> dict[str, Any]:
        """Abort active requests and reset ``supersede_group`` watermarks for session."""
        sid = str(session_id or "default")
        abort_res = self.abort(session_id=sid, reason="session_cleared")
        with self._lock:
            for key in [k for k in self._latest_seq if k[0] == sid]:
                self._latest_seq.pop(key, None)
        return abort_res

    def stats(self) -> dict[str, Any]:
        """Return session control statistics."""
        with self._lock:
            return {
                "inflight_requests": len(self._inflight),
                "tracked_groups": len(self._latest_seq),
                "aborted_total": self._aborted_total,
                "stale_dropped_total": self._stale_dropped_total,
                "superseded_inflight_total": self._superseded_inflight_total,
            }
