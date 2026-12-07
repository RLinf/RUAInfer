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

"""Ingress media pipeline offloading decode/resize/encode from RUA agents."""

from __future__ import annotations

import base64
import hashlib
import io
import struct
import threading
import time
import uuid
import zlib
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def detect_media_type(data: bytes) -> str:
    """Detect image MIME subtype from raw encoded bytes."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "application/octet-stream"


def _png_dimensions(data: bytes) -> tuple[int, int]:
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        w, h = struct.unpack(">II", data[16:24])
        return int(w), int(h)
    return (0, 0)


def _encode_png_stdlib(rgb: np.ndarray) -> bytes:
    """Encode an HxWx3 uint8 array to PNG without requiring Pillow."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    height, width = arr.shape[:2]
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(height))
    compressed = zlib.compress(rows, level=1)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def _resize_rgb_array(rgb: np.ndarray, max_side: int | None) -> np.ndarray:
    if max_side is None or max_side <= 0:
        return rgb
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return rgb
    scale = float(max_side) / float(longest)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    try:
        from PIL import Image

        pil = Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8))
        resized = pil.resize((new_w, new_h), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)
    except ImportError:
        row_idx = np.linspace(0, h - 1, new_h, dtype=np.intp)
        col_idx = np.linspace(0, w - 1, new_w, dtype=np.intp)
        return np.ascontiguousarray(rgb[row_idx][:, col_idx], dtype=np.uint8)


def _decode_bytes_to_rgb(raw: bytes) -> np.ndarray:
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    except ImportError as exc:
        raise ValueError(
            "Pillow is required to decode compressed image bytes into RGB arrays"
        ) from exc


def _encode_rgb_bytes(
    rgb: np.ndarray, *, image_format: str, jpeg_quality: int
) -> tuple[str, bytes]:
    fmt = image_format.lower().strip()
    if fmt == "jpg":
        fmt = "jpeg"
    if fmt not in {"jpeg", "png", "webp"}:
        fmt = "jpeg"
    try:
        from PIL import Image

        pil = Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8))
        buf = io.BytesIO()
        if fmt == "jpeg":
            pil.convert("RGB").save(buf, format="JPEG", quality=int(jpeg_quality))
            return "image/jpeg", buf.getvalue()
        if fmt == "webp":
            pil.convert("RGB").save(buf, format="WEBP", quality=int(jpeg_quality))
            return "image/webp", buf.getvalue()
        pil.save(buf, format="PNG")
        return "image/png", buf.getvalue()
    except ImportError:
        return "image/png", _encode_png_stdlib(rgb)


@dataclass
class MediaFrame:
    """Normalized frame stored by the RUAInfer ingress media pipeline."""

    frame_id: str
    content_sha256: str
    rgb: np.ndarray | None
    encoded_bytes: bytes | None
    media_type: str
    width: int
    height: int
    camera: str = "primary"
    timestamp_s: float = field(default_factory=time.time)
    meta: dict[str, Any] = field(default_factory=dict)


class IngressMediaPipeline:
    """Decodes, hashes, resizes, and encodes multimodal frames on the infra tier."""

    def __init__(self, *, max_encode_cache_entries: int = 512) -> None:
        self._max_encode_cache_entries = max(16, int(max_encode_cache_entries))
        self._lock = threading.Lock()
        self._encode_cache: OrderedDict[tuple[str, int | None, str, int], str] = (
            OrderedDict()
        )
        self._ingest_count = 0
        self._cache_hits = 0

    def ingest(
        self,
        payload: Any,
        *,
        camera: str = "primary",
        max_side: int | None = None,
        target_format: str | None = None,
        jpeg_quality: int = 80,
        timestamp_s: float | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> MediaFrame:
        """Ingest numpy RGB, raw image bytes, data URL, or mapping into a ``MediaFrame``."""
        ts = float(timestamp_s) if timestamp_s is not None else time.time()
        extra_meta = dict(meta or {})

        rgb: np.ndarray | None = None
        encoded_bytes: bytes | None = None
        media_type = "application/octet-stream"
        width = 0
        height = 0

        if isinstance(payload, np.ndarray):
            arr = np.asarray(payload)
            if arr.ndim == 2:
                arr = np.repeat(arr[:, :, None], 3, axis=2)
            elif arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[:, :, :3]
            if arr.ndim != 3 or arr.shape[2] < 3:
                raise ValueError(f"expected HxWx3 numpy image, got shape {arr.shape}")
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            if max_side is not None:
                arr = _resize_rgb_array(arr, max_side)
            rgb = arr if arr.flags["C_CONTIGUOUS"] else np.ascontiguousarray(arr)
            height, width = rgb.shape[:2]
            media_type = "image/x-raw-rgb"
            sha_input = rgb.tobytes()
            if target_format is not None:
                media_type, encoded_bytes = _encode_rgb_bytes(
                    rgb, image_format=target_format, jpeg_quality=jpeg_quality
                )
        else:
            raw_bytes: bytes
            if isinstance(payload, Mapping):
                if "rgb" in payload and isinstance(payload["rgb"], np.ndarray):
                    return self.ingest(
                        payload["rgb"],
                        camera=str(payload.get("camera", camera)),
                        max_side=max_side,
                        target_format=target_format,
                        jpeg_quality=jpeg_quality,
                        timestamp_s=payload.get("timestamp_s", ts),
                        meta=payload.get("meta") or extra_meta,
                    )
                if "bytes" in payload and isinstance(
                    payload["bytes"], (bytes, bytearray, memoryview)
                ):
                    raw_bytes = bytes(payload["bytes"])
                    media_type = str(
                        payload.get("media_type") or detect_media_type(raw_bytes)
                    )
                elif "data_url" in payload and isinstance(payload["data_url"], str):
                    return self.ingest(
                        payload["data_url"],
                        camera=str(payload.get("camera", camera)),
                        max_side=max_side,
                        target_format=target_format,
                        jpeg_quality=jpeg_quality,
                        timestamp_s=payload.get("timestamp_s", ts),
                        meta=payload.get("meta") or extra_meta,
                    )
                else:
                    raise ValueError(
                        "mapping media payload must contain 'rgb', 'bytes', or 'data_url'"
                    )
            elif isinstance(payload, (bytes, bytearray, memoryview)):
                raw_bytes = bytes(payload)
                media_type = detect_media_type(raw_bytes)
            elif isinstance(payload, str):
                text = payload.strip()
                if text.startswith("data:") and ";base64," in text:
                    header, b64_part = text.split(";base64,", 1)
                    media_type = header[5:] or "application/octet-stream"
                    raw_bytes = base64.b64decode(b64_part)
                else:
                    raise ValueError(
                        "string media payload must be a base64 'data:image/...' URL"
                    )
            else:
                raise TypeError(
                    f"unsupported media payload type {type(payload).__name__}"
                )

            encoded_bytes = raw_bytes
            if media_type == "application/octet-stream":
                media_type = detect_media_type(raw_bytes)
            width, height = _png_dimensions(raw_bytes)
            if max_side is not None or target_format is not None:
                try:
                    decoded = _decode_bytes_to_rgb(raw_bytes)
                    rgb = _resize_rgb_array(decoded, max_side)
                    height, width = rgb.shape[:2]
                    if target_format is not None:
                        media_type, encoded_bytes = _encode_rgb_bytes(
                            rgb, image_format=target_format, jpeg_quality=jpeg_quality
                        )
                except ValueError:
                    pass
            elif width == 0 or height == 0:
                try:
                    from PIL import Image

                    with Image.open(io.BytesIO(raw_bytes)) as img:
                        width, height = img.size
                except Exception:
                    pass
            sha_input = rgb.tobytes() if rgb is not None else encoded_bytes or b""

        digest = hashlib.sha256(sha_input).hexdigest()
        with self._lock:
            self._ingest_count += 1
        return MediaFrame(
            frame_id=uuid.uuid4().hex[:16],
            content_sha256=digest,
            rgb=rgb,
            encoded_bytes=encoded_bytes,
            media_type=media_type,
            width=int(width),
            height=int(height),
            camera=str(camera or "primary"),
            timestamp_s=ts,
            meta=extra_meta,
        )

    def to_rgb_array(self, frame: MediaFrame) -> np.ndarray:
        """Return contiguous uint8 HxWx3 RGB ndarray for ``frame``."""
        if frame.rgb is not None:
            return frame.rgb
        if frame.encoded_bytes is not None:
            rgb = _decode_bytes_to_rgb(frame.encoded_bytes)
            frame.rgb = rgb
            frame.height, frame.width = rgb.shape[:2]
            return rgb
        raise ValueError(f"MediaFrame {frame.frame_id!r} has neither rgb nor bytes")

    def to_data_url(
        self,
        frame: MediaFrame,
        *,
        max_side: int | None = None,
        image_format: str = "jpeg",
        jpeg_quality: int = 80,
    ) -> str:
        """Encode ``frame`` as a cached base64 ``data:image/...`` URL."""
        req_fmt = image_format.lower().strip()
        if req_fmt == "jpg":
            req_fmt = "jpeg"
        key = (frame.content_sha256, max_side, req_fmt, int(jpeg_quality))
        with self._lock:
            cached = self._encode_cache.get(key)
            if cached is not None:
                self._encode_cache.move_to_end(key)
                self._cache_hits += 1
                return cached

        if (
            frame.encoded_bytes is not None
            and frame.media_type == f"image/{req_fmt}"
            and (
                max_side is None
                or (frame.width and max(frame.width, frame.height) <= max_side)
            )
        ):
            mime = frame.media_type
            raw = frame.encoded_bytes
        else:
            try:
                rgb = self.to_rgb_array(frame)
                if max_side is not None:
                    rgb = _resize_rgb_array(rgb, max_side)
                mime, raw = _encode_rgb_bytes(
                    rgb, image_format=req_fmt, jpeg_quality=jpeg_quality
                )
            except ValueError:
                if frame.encoded_bytes is None:
                    raise
                mime = frame.media_type
                raw = frame.encoded_bytes

        data_url = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
        with self._lock:
            self._encode_cache[key] = data_url
            self._encode_cache.move_to_end(key)
            while len(self._encode_cache) > self._max_encode_cache_entries:
                self._encode_cache.popitem(last=False)
        return data_url

    def stats(self) -> dict[str, Any]:
        """Return media pipeline counters."""
        with self._lock:
            return {
                "ingested_frames": self._ingest_count,
                "encode_cache_entries": len(self._encode_cache),
                "encode_cache_hits": self._cache_hits,
            }
