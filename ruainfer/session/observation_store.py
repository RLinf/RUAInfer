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

"""Session-scoped observation ring buffer and cross-role ``frame_ref`` store."""

from __future__ import annotations

import threading
import time
import urllib.parse
import uuid
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ruainfer.media.pipeline import IngressMediaPipeline, MediaFrame

FRAME_REF_SCHEME = "ruainfer://frame/"


def parse_frame_uri_options(
    value: Any,
) -> tuple[str | None, dict[str, Any]]:
    """Extract ``(frame_ref, render_options)`` if ``value`` encodes a frame ref."""
    if isinstance(value, str):
        raw = value.strip()
        if raw.startswith(FRAME_REF_SCHEME):
            rest = raw[len(FRAME_REF_SCHEME) :]
            if "?" in rest:
                ref_part, query_part = rest.split("?", 1)
                params = urllib.parse.parse_qs(query_part)
                opts: dict[str, Any] = {}
                if "max_side" in params and params["max_side"][0]:
                    opts["max_side"] = int(params["max_side"][0])
                fmt_val = params.get("format") or params.get("image_format")
                if fmt_val and fmt_val[0]:
                    opts["image_format"] = str(fmt_val[0])
                q_val = params.get("quality") or params.get("jpeg_quality")
                if q_val and q_val[0]:
                    opts["jpeg_quality"] = int(q_val[0])
                return ref_part.strip("/") or None, opts
            return rest.strip("/") or None, {}
        return None, {}
    if isinstance(value, Mapping):
        ref = value.get("frame_ref") or value.get("__ruainfer_frame_ref__")
        if isinstance(ref, str) and ref.strip():
            cleaned = ref.strip()
            if cleaned.startswith(FRAME_REF_SCHEME):
                return parse_frame_uri_options(cleaned)
            opts = {}
            for key in ("max_side", "image_format", "jpeg_quality"):
                if value.get(key) is not None:
                    opts[key] = value[key]
            return cleaned, opts
    return None, {}


def parse_frame_ref(value: Any) -> str | None:
    """Return bare ``frame_ref`` identifier if ``value`` references a stored frame."""
    ref, _ = parse_frame_uri_options(value)
    return ref


@dataclass
class ObservationEntry:
    """Single timestamped multimodal observation inside a session ring buffer."""

    session_id: str
    observation_id: str
    seq: int
    timestamp_s: float
    frames: dict[str, str] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)


class ObservationStore:
    """Bounded per-session observation ring buffer and global ``frame_ref`` cache."""

    def __init__(
        self,
        *,
        media_pipeline: IngressMediaPipeline | None = None,
        max_entries_per_session: int = 128,
        max_total_frames: int = 1024,
        ttl_s: float = 300.0,
    ) -> None:
        self._media = media_pipeline or IngressMediaPipeline()
        self._max_entries_per_session = max(4, int(max_entries_per_session))
        self._max_total_frames = max(16, int(max_total_frames))
        self._ttl_s = max(1.0, float(ttl_s))
        self._lock = threading.Lock()
        self._frames: OrderedDict[str, tuple[MediaFrame, str, float]] = OrderedDict()
        self._sha_to_ref: dict[tuple[str, str], str] = {}
        self._sessions: dict[str, deque[ObservationEntry]] = {}
        self._session_seqs: dict[str, int] = {}
        self._put_count = 0
        self._resolve_hits = 0
        self._dedup_hits = 0

    @property
    def media_pipeline(self) -> IngressMediaPipeline:
        """Return underlying ``IngressMediaPipeline``."""
        return self._media

    def _prune_expired_locked(self, now: float) -> None:
        cutoff = now - self._ttl_s
        stale_refs = [ref for ref, (_, _, ts) in self._frames.items() if ts < cutoff]
        for ref in stale_refs:
            self._drop_frame_locked(ref)

    def _drop_frame_locked(self, ref: str) -> None:
        item = self._frames.pop(ref, None)
        if item is not None:
            frame, session_id, _ = item
            sha_key = (session_id, frame.content_sha256)
            if self._sha_to_ref.get(sha_key) == ref:
                self._sha_to_ref.pop(sha_key, None)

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
        """Ingest camera frames once and return reusable ``frame_ref`` handles."""
        sid = str(session_id or "default")
        now = time.time()
        obs_ts = float(timestamp_s) if timestamp_s is not None else now
        obs_id = str(observation_id or f"obs_{uuid.uuid4().hex[:12]}")

        normalized_inputs: list[tuple[str, Any, dict[str, Any]]] = []
        if isinstance(frames, Mapping):
            for cam, payload in frames.items():
                normalized_inputs.append((str(cam), payload, {}))
        else:
            for idx, item in enumerate(frames):
                if isinstance(item, Mapping):
                    cam = str(
                        item.get("camera")
                        or item.get("camera_id")
                        or item.get("label")
                        or f"cam_{idx}"
                    )
                    item_meta = dict(item.get("meta") or {})
                    normalized_inputs.append((cam, item, item_meta))
                else:
                    normalized_inputs.append((f"cam_{idx}", item, {}))

        ingested: list[tuple[str, MediaFrame]] = []
        for cam, payload, item_meta in normalized_inputs:
            frame = self._media.ingest(
                payload,
                camera=cam,
                max_side=max_side,
                timestamp_s=obs_ts,
                meta=item_meta,
            )
            ingested.append((cam, frame))

        with self._lock:
            self._prune_expired_locked(now)
            self._put_count += 1
            next_seq = (
                int(seq) if seq is not None else self._session_seqs.get(sid, 0) + 1
            )
            self._session_seqs[sid] = max(self._session_seqs.get(sid, 0), next_seq)

            cam_map: dict[str, str] = {}
            frame_summaries: list[dict[str, Any]] = []
            for cam, frame in ingested:
                sha_key = (sid, frame.content_sha256)
                existing_ref = self._sha_to_ref.get(sha_key)
                if existing_ref is not None and existing_ref in self._frames:
                    ref = existing_ref
                    existing_frame, _, _ = self._frames[ref]
                    self._frames[ref] = (existing_frame, sid, now)
                    self._frames.move_to_end(ref)
                    dedup = True
                    self._dedup_hits += 1
                    stored_frame = existing_frame
                else:
                    ref = frame.frame_id
                    self._frames[ref] = (frame, sid, now)
                    self._frames.move_to_end(ref)
                    self._sha_to_ref[sha_key] = ref
                    dedup = False
                    stored_frame = frame

                while len(self._frames) > self._max_total_frames:
                    oldest_ref, _ = self._frames.popitem(last=False)
                    for k, v in list(self._sha_to_ref.items()):
                        if v == oldest_ref:
                            self._sha_to_ref.pop(k, None)

                cam_map[cam] = ref
                frame_summaries.append(
                    {
                        "camera": cam,
                        "frame_ref": ref,
                        "frame_uri": f"{FRAME_REF_SCHEME}{ref}",
                        "width": stored_frame.width,
                        "height": stored_frame.height,
                        "media_type": stored_frame.media_type,
                        "content_sha256": stored_frame.content_sha256,
                        "deduplicated": dedup,
                    }
                )

            ring = self._sessions.setdefault(
                sid, deque(maxlen=self._max_entries_per_session)
            )
            entry = ObservationEntry(
                session_id=sid,
                observation_id=obs_id,
                seq=next_seq,
                timestamp_s=obs_ts,
                frames=cam_map,
                state=dict(state or {}),
            )
            ring.append(entry)

        return {
            "session_id": sid,
            "observation_id": obs_id,
            "seq": next_seq,
            "timestamp_s": obs_ts,
            "frames": frame_summaries,
        }

    def resolve(self, frame_ref: str) -> MediaFrame | None:
        """Resolve ``frame_ref`` (or ``ruainfer://frame/<id>`` URI) to ``MediaFrame``."""
        parsed = parse_frame_ref(frame_ref)
        ref = parsed if parsed is not None else str(frame_ref).strip()
        with self._lock:
            item = self._frames.get(ref)
            if item is None:
                return None
            frame, sid, _ = item
            self._frames[ref] = (frame, sid, time.time())
            self._frames.move_to_end(ref)
            self._resolve_hits += 1
            return frame

    def resolve_rgb(self, frame_ref: str) -> np.ndarray:
        """Resolve ``frame_ref`` to a contiguous uint8 HxWx3 RGB ndarray."""
        frame = self.resolve(frame_ref)
        if frame is None:
            raise KeyError(f"unknown or expired frame_ref {frame_ref!r}")
        return self._media.to_rgb_array(frame)

    def resolve_data_url(
        self,
        value: Any,
        *,
        max_side: int | None = None,
        image_format: str = "jpeg",
        jpeg_quality: int = 80,
    ) -> str:
        """Resolve a ``frame_ref`` / URI to a cached ``data:image/...`` base64 URL."""
        ref, uri_opts = parse_frame_uri_options(value)
        if ref is None:
            ref = str(value).strip()
        frame = self.resolve(ref)
        if frame is None:
            raise KeyError(f"unknown or expired frame_ref {ref!r}")
        return self._media.to_data_url(
            frame,
            max_side=uri_opts.get("max_side", max_side),
            image_format=str(uri_opts.get("image_format", image_format)),
            jpeg_quality=int(uri_opts.get("jpeg_quality", jpeg_quality)),
        )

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
        """Return chronological temporal window ``[oldest -> newest]`` for ``session_id``."""
        sid = str(session_id or "default")
        with self._lock:
            entries = list(self._sessions.get(sid, ()))

        if not entries:
            return []

        if target_fps is not None and target_fps > 0 and len(entries) > 1:
            min_dt = 1.0 / float(target_fps)
            sampled_rev: list[ObservationEntry] = [entries[-1]]
            last_ts = entries[-1].timestamp_s
            for entry in reversed(entries[:-1]):
                if last_ts - entry.timestamp_s + 1e-9 >= min_dt:
                    sampled_rev.append(entry)
                    last_ts = entry.timestamp_s
            selected = list(reversed(sampled_rev))
        else:
            step = max(1, int(stride))
            selected = entries[::step]
            if entries[-1] not in selected:
                selected.append(entries[-1])

        if length > 0:
            selected = selected[-int(length) :]

        rows: list[dict[str, Any]] = []
        for entry in selected:
            frames_map = (
                {camera: entry.frames[camera]}
                if camera is not None and camera in entry.frames
                else dict(entry.frames)
            )
            row: dict[str, Any] = {
                "session_id": entry.session_id,
                "observation_id": entry.observation_id,
                "seq": entry.seq,
                "timestamp_s": entry.timestamp_s,
                "frames": frames_map,
                "state": dict(entry.state),
            }
            if include_frames:
                hydrated: dict[str, Any] = {}
                for cam_name, ref in frames_map.items():
                    try:
                        hydrated[cam_name] = self.resolve_rgb(ref)
                    except (KeyError, ValueError):
                        pass
                row["rgb_frames"] = hydrated
            rows.append(row)
        return rows

    def evict_session(self, session_id: str, *, keep_latest: int = 0) -> int:
        """Evict stored observations and frame buffers for ``session_id``."""
        sid = str(session_id or "default")
        removed = 0
        with self._lock:
            ring = self._sessions.get(sid)
            if ring is not None:
                if keep_latest > 0:
                    kept = list(ring)[-int(keep_latest) :]
                    keep_refs = {ref for e in kept for ref in e.frames.values()}
                    self._sessions[sid] = deque(
                        kept, maxlen=self._max_entries_per_session
                    )
                else:
                    keep_refs = set()
                    self._sessions.pop(sid, None)
                    self._session_seqs.pop(sid, None)
            else:
                keep_refs = set()

            to_drop = [
                ref
                for ref, (_, owner_sid, _) in self._frames.items()
                if owner_sid == sid and ref not in keep_refs
            ]
            for ref in to_drop:
                self._drop_frame_locked(ref)
                removed += 1
        return removed

    def stats(self) -> dict[str, Any]:
        """Return observation store occupancy and cache reuse counters."""
        with self._lock:
            return {
                "active_sessions": len(self._sessions),
                "stored_frames": len(self._frames),
                "puts": self._put_count,
                "resolve_hits": self._resolve_hits,
                "dedup_hits": self._dedup_hits,
                "media": self._media.stats(),
            }
