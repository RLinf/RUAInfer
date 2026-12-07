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

"""FastSAM-x + SigLIP2 model adapter fulfilling the ``segmenter`` role."""

from __future__ import annotations

import base64
import io
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ruainfer.core.config import ModelConfig
from ruainfer.core.roles import ModelRole
from ruainfer.models.base import ModelAdapter
from ruainfer.models.registry import register_adapter

NEGATIVE_PROMPTS: tuple[str, ...] = (
    "a photo of a robot arm.",
    "a photo of a robot gripper.",
    "a photo of an empty background.",
)

DEFAULT_ALLOWED_CATEGORIES: tuple[str, ...] = (
    "table",
    "counter",
    "cabinet",
    "drawer",
    "handle",
    "stove",
    "sink",
    "cup",
    "bowl",
    "plate",
    "bottle",
    "box",
    "unknown",
)


def validate_vocabulary(
    allowed_categories: list[str] | tuple[str, ...] | None,
    *,
    max_categories: int = 64,
) -> list[str] | None:
    """Validate an operator-owned closed-set vocabulary containing ``unknown``."""
    if allowed_categories is None:
        return None
    items = list(allowed_categories)
    if (
        not 1 <= len(items) <= max_categories
        or any(
            not isinstance(s, str)
            or not 1 <= len(s) <= 80
            or s != s.strip()
            or any(ord(c) < 32 for c in s)
            for s in items
        )
        or len(set(items)) != len(items)
        or "unknown" not in items
    ):
        raise ValueError(
            f"allowed_categories requires 1-{max_categories} unique short labels "
            "including 'unknown'"
        )
    return items


def region_crops(
    rgb: np.ndarray,
    masks: list[np.ndarray],
    *,
    style: str = "masked_gray",
    padding: int = 8,
) -> list[Any]:
    """Crop each binary mask from ``rgb``; ``masked_gray`` fills outside with 127."""
    from PIL import Image

    if style not in {"bbox", "masked_gray"} or padding < 0:
        raise ValueError("invalid region crop configuration")
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("RGB must be HxWx3 uint8")
    crops: list[Any] = []
    for mask in masks:
        if mask.dtype != bool or mask.shape != rgb.shape[:2] or not mask.any():
            raise ValueError("nonempty boolean mask must align with RGB")
        rows, cols = np.where(mask)
        left = max(0, int(cols.min()) - padding)
        top = max(0, int(rows.min()) - padding)
        right = min(rgb.shape[1], int(cols.max()) + padding + 1)
        bottom = min(rgb.shape[0], int(rows.max()) + padding + 1)
        crop = rgb[top:bottom, left:right].copy()
        if style == "masked_gray":
            crop[~mask[top:bottom, left:right]] = 127
        crops.append(Image.fromarray(crop))
    return crops


def rank_regions(
    scores: np.ndarray,
    labels: list[str],
    *,
    reject_margin: float = 0.02,
) -> list[dict[str, Any]]:
    """Rank positive categories against distractor prompts with rejection margins."""
    if not labels or len(labels) != len(set(labels)) or "unknown" in labels:
        raise ValueError("labels must be unique non-unknown categories")
    if (
        scores.ndim != 2
        or scores.shape[1] < len(labels)
        or not np.isfinite(scores).all()
        or reject_margin < 0
    ):
        raise ValueError("invalid score matrix or reject margin")
    result: list[dict[str, Any]] = []
    for row in scores:
        order = np.argsort(-row[: len(labels)], kind="stable")
        best = int(order[0])
        second = float(row[order[1]]) if len(order) > 1 else -1.0
        negative = float(row[len(labels) :].max()) if len(row) > len(labels) else -1.0
        margin = float(row[best]) - max(second, negative)
        rejected = negative >= float(row[best]) or margin < reject_margin
        result.append(
            {
                "closed_set_label": labels[best],
                "category": "unknown" if rejected else labels[best],
                "cosine_margin": margin,
                "negative_max_cosine": negative,
                "top3": [
                    {"label": labels[int(i)], "cosine": float(row[int(i)])}
                    for i in order[:3]
                ],
                "rejection_rule": "generic_negative_or_uncalibrated_cosine_margin",
            }
        )
    return result


def accepted_label(row: dict[str, Any], policy: str) -> str:
    """Resolve final label from raw matching row and configured rejection policy."""
    if policy == "margin":
        return str(row["category"])
    if policy == "negative_only":
        return (
            str(row["closed_set_label"])
            if row["top3"][0]["cosine"] > row["negative_max_cosine"]
            else "unknown"
        )
    raise ValueError(f"unknown label policy: {policy!r}")


def image_sector(mask: np.ndarray) -> dict[str, str]:
    """Compute coarse image-plane bearing using mask pixel medians."""
    rows, cols = np.where(mask)
    if not len(rows):
        raise ValueError("cannot assign a bearing to an empty mask")
    x = float(np.median(cols) / mask.shape[1])
    y = float(np.median(rows) / mask.shape[0])
    return {
        "horizontal": ("left", "center", "right")[min(2, int(x * 3))],
        "vertical": ("upper", "middle", "lower")[min(2, int(y * 3))],
        "reference_frame": "image_pixels_not_world_axes",
        "method": "mask_median_equal_image_thirds",
    }


def mask_to_box_xyxy(mask: np.ndarray) -> list[float] | None:
    """Compute unified ``box_xyxy = [x1, y1, x2, y2]`` from a 2D boolean mask."""
    rows, cols = np.where(mask)
    if not len(rows):
        return None
    return [
        float(cols.min()),
        float(rows.min()),
        float(cols.max() + 1),
        float(rows.max() + 1),
    ]


def decode_image_rgb(image: Any) -> np.ndarray:
    """Decode ``np.ndarray``, image bytes, or base64 string into HxWx3 uint8 RGB."""
    if isinstance(image, np.ndarray):
        arr = np.ascontiguousarray(image, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"expected HxWx3 uint8 RGB ndarray, got {arr.shape}")
        return arr

    from PIL import Image

    if isinstance(image, (bytes, bytearray, memoryview)):
        raw = bytes(image)
    elif isinstance(image, str):
        raw = base64.b64decode(image, validate=True)
    else:
        raise ValueError(f"unsupported image input type: {type(image).__name__}")
    if not raw:
        raise ValueError("image payload is empty")
    with Image.open(io.BytesIO(raw)) as src:
        return np.ascontiguousarray(np.asarray(src.convert("RGB"), dtype=np.uint8))


def encode_bool_mask(mask: np.ndarray) -> dict[str, Any]:
    """Compactly encode a 2D boolean mask for JSON fallback payloads."""
    arr = np.ascontiguousarray(mask, dtype=bool)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D boolean mask, got shape {arr.shape}")
    packed = np.packbits(arr.reshape(-1), bitorder="little")
    compressed = zlib.compress(packed.tobytes(), level=1)
    return {
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "b64": base64.b64encode(compressed).decode("ascii"),
    }


def decode_bool_mask(
    payload: Any,
    *,
    expected_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Decode either an ndarray or packed dict into a 2D boolean mask."""
    if isinstance(payload, np.ndarray):
        arr = np.ascontiguousarray(payload, dtype=bool)
        if arr.ndim != 2:
            raise ValueError(f"expected 2D mask ndarray, got shape {arr.shape}")
        if expected_shape is not None and arr.shape != expected_shape:
            raise ValueError(
                f"mask shape {arr.shape} differs from expected {expected_shape}"
            )
        return arr
    if not isinstance(payload, dict) or "shape" not in payload or "b64" not in payload:
        raise ValueError(
            "bool mask payload must be an ndarray or {'shape', 'b64'} dict"
        )
    shape = payload["shape"]
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 2
        or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
            for dim in shape
        )
    ):
        raise ValueError(f"bool mask shape must be two positive ints, got {shape!r}")
    h, w = int(shape[0]), int(shape[1])
    if expected_shape is not None and (h, w) != expected_shape:
        raise ValueError(
            f"bool mask shape {(h, w)} differs from expected shape {expected_shape}"
        )
    expected_nbytes = (h * w + 7) // 8
    compressed = base64.b64decode(str(payload["b64"]).encode("ascii"))
    raw = zlib.decompress(compressed)
    if len(raw) != expected_nbytes:
        raise ValueError(
            f"bool mask decompressed length mismatch: expected {expected_nbytes}, "
            f"got {len(raw)}"
        )
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
    return bits[: h * w].reshape((h, w)).astype(bool)


class _PyTorchRegionFrontend:
    """Lazy PyTorch FastSAM-x + SigLIP2 frontend."""

    def __init__(self, config: ModelConfig) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor
        from ultralytics import FastSAM

        args = config.engine_args
        detector_ckpt = str(
            args.get("detector_checkpoint")
            or (
                "FastSAM-x.pt"
                if config.model_id == "FastSAM-x+SigLIP2"
                else config.model_id
            )
        )
        matcher_ckpt = str(
            args.get("matcher_checkpoint")
            or args.get("siglip_checkpoint")
            or "google/siglip2-base-patch16-224"
        )
        local_only = bool(args.get("local_files_only", False))
        if (local_only or detector_ckpt.startswith(("/", "."))) and not Path(
            detector_ckpt
        ).is_file():
            raise ValueError(
                "FastPerceptionAdapter requires an existing detector_checkpoint "
                f"when local_files_only or path is specified (got {detector_ckpt!r})"
            )
        if (local_only or matcher_ckpt.startswith(("/", "."))) and not Path(
            matcher_ckpt
        ).is_dir():
            raise ValueError(
                "FastPerceptionAdapter requires an existing matcher_checkpoint "
                f"directory when local_files_only or path is specified (got {matcher_ckpt!r})"
            )
        vocab = validate_vocabulary(
            args.get("allowed_categories", DEFAULT_ALLOWED_CATEGORIES)
        )
        assert vocab is not None
        self.device = str(
            args.get("device") or ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self.image_size = int(args.get("image_size", 640))
        self.proposal_confidence = float(args.get("proposal_confidence", 0.4))
        self.max_proposals = int(args.get("max_proposals", 100))
        self.min_mask_pixels = int(args.get("min_mask_pixels", 24))
        self.label_policy = str(args.get("label_policy", "negative_only"))
        self.reject_margin = float(args.get("reject_margin", 0.02))
        self.labels = [c for c in vocab if c != "unknown"]

        self._torch = torch
        self.detector = FastSAM(detector_ckpt).to(self.device)
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._dtype = dtype
        self.processor = AutoProcessor.from_pretrained(
            matcher_ckpt, local_files_only=local_only, use_fast=True
        )
        self.matcher = (
            AutoModel.from_pretrained(
                matcher_ckpt, local_files_only=local_only, dtype=dtype
            )
            .eval()
            .to(self.device)
        )
        prompts = [f"a photo of a {label}." for label in self.labels] + list(
            NEGATIVE_PROMPTS
        )
        text = self.processor(
            text=prompts, padding="max_length", truncation=True, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            out = self.matcher.get_text_features(**text)
            feat = out.pooler_output if hasattr(out, "pooler_output") else out
            self.text_features = torch.nn.functional.normalize(feat.float(), dim=-1)

    def perceive_raw(
        self,
        observation_id: str,
        items: list[tuple[np.ndarray, np.ndarray]],
    ) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
        torch = self._torch
        started = time.perf_counter()
        predict_kwargs: dict[str, Any] = {
            "imgsz": self.image_size,
            "conf": self.proposal_confidence,
            "device": self.device,
            "retina_masks": True,
            "verbose": False,
            "save": False,
            "iou": 0.9,
            "max_det": self.max_proposals,
            "batch": len(items),
        }
        if self.device.startswith("cuda"):
            predict_kwargs["half"] = True
        results = self.detector.predict(
            [rgb[..., ::-1].copy() for rgb, _ in items],
            **predict_kwargs,
        )
        proposals: list[list[tuple[np.ndarray, float, np.ndarray]]] = []
        for (rgb, valid_depth), result in zip(items, results, strict=True):
            masks = (
                result.masks.data.cpu().numpy().astype(bool)
                if result.masks is not None
                else []
            )
            boxes = result.boxes.data.cpu().numpy() if result.boxes is not None else []
            kept: list[tuple[np.ndarray, float, np.ndarray]] = []
            for mask, box in zip(masks, boxes, strict=True):
                valid = mask & valid_depth
                if int(valid.sum()) < self.min_mask_pixels:
                    continue
                kept.append((mask, float(box[4]), valid))
            proposals.append(kept)

        crops = [
            crop
            for (rgb, _), kept in zip(items, proposals, strict=True)
            for crop in region_crops(rgb, [m for m, _, _ in kept], style="masked_gray")
        ]
        if crops:
            with torch.inference_mode():
                proc_kwargs: dict[str, Any] = {"images": crops, "return_tensors": "pt"}
                if self.device.startswith("cuda"):
                    proc_kwargs["device"] = self.device
                pixels = self.processor.image_processor(**proc_kwargs)[
                    "pixel_values"
                ].to(self.device, dtype=self._dtype)
                out = self.matcher.get_image_features(pixel_values=pixels)
                feat = out.pooler_output if hasattr(out, "pooler_output") else out
                norm = torch.nn.functional.normalize(feat.float(), dim=-1)
                scores = (norm @ self.text_features.T).cpu().numpy()
                ranked = rank_regions(
                    scores, self.labels, reject_margin=self.reject_margin
                )
        else:
            ranked = []

        per_frame: list[list[dict[str, Any]]] = []
        offset = 0
        for kept in proposals:
            recognized: list[dict[str, Any]] = []
            for idx, (mask, score_det, valid) in enumerate(kept):
                match_row = ranked[offset]
                offset += 1
                category = accepted_label(match_row, self.label_policy)
                recognized.append(
                    {
                        "score": score_det,
                        "valid_mask": valid,
                        "box_xyxy": mask_to_box_xyxy(valid),
                        "label": {
                            "region_id": f"r{idx}",
                            "category": category,
                            "description": category,
                            "kind": "unknown" if category == "unknown" else "object",
                        },
                        "matching": match_row,
                        "image_sector": image_sector(mask),
                    }
                )
            per_frame.append(recognized)

        elapsed = time.perf_counter() - started
        return per_frame, {
            "observation_id": observation_id,
            "frontend_seconds": elapsed,
            "num_frames": len(items),
        }


@register_adapter("fast_perception")
class FastPerceptionAdapter(ModelAdapter):
    """Segmenter adapter wrapping FastSAM-x + SigLIP2 perception and segmentation."""

    adapter_name = "fast_perception"
    supported_roles = frozenset({ModelRole.SEGMENTER})
    default_capabilities = ("perceive", "segment")

    def __init__(
        self,
        config: ModelConfig,
        *,
        perceive_fn: Callable[
            [str, list[tuple[np.ndarray, np.ndarray]]],
            tuple[list[list[dict[str, Any]]], dict[str, Any]],
        ]
        | None = None,
    ) -> None:
        super().__init__(config)
        self._perceive_fn = perceive_fn
        self._frontend: _PyTorchRegionFrontend | None = None
        self._lock = threading.Lock()
        if perceive_fn is not None:
            self._loaded = True

    def load(self) -> None:
        """Lazily initialize FastSAM-x and SigLIP2 on the configured device."""
        if self._loaded:
            return
        self._frontend = _PyTorchRegionFrontend(self.config)
        self._loaded = True

    def describe(self) -> dict[str, Any]:
        """Return adapter metadata and closed-set vocabulary summary."""
        base = super().describe()
        vocab = list(
            self.config.engine_args.get(
                "allowed_categories", DEFAULT_ALLOWED_CATEGORIES
            )
        )
        base.update(
            {
                "allowed_categories": vocab,
                "label_policy": str(
                    self.config.engine_args.get("label_policy", "negative_only")
                ),
                "image_size": int(self.config.engine_args.get("image_size", 640)),
            }
        )
        return base

    def perceive(
        self,
        observation_id: str,
        frames: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Run batched perception over observation frames.

        Args:
            observation_id: Unique identifier for the observation batch.
            frames: List of frame dicts with ``rgb`` (or ``rgb_png_b64``) and
                optional ``valid_depth`` boolean mask.

        Returns:
            Dictionary with ``observation_id``, ``frames``, and ``stats``.
        """
        if not isinstance(observation_id, str) or not observation_id:
            raise ValueError("observation_id must be a non-empty string")
        if not isinstance(frames, list) or not frames:
            raise ValueError("frames must be a non-empty list")

        raw_inputs: list[tuple[np.ndarray, np.ndarray]] = []
        for item in frames:
            rgb_raw = item.get("rgb", item.get("rgb_png_b64"))
            if rgb_raw is None:
                raise ValueError("each frame requires 'rgb' (or 'rgb_png_b64')")
            rgb = decode_image_rgb(rgb_raw)
            depth_raw = item.get("valid_depth")
            if depth_raw is None:
                valid_depth = np.ones(rgb.shape[:2], dtype=bool)
            else:
                valid_depth = decode_bool_mask(depth_raw, expected_shape=rgb.shape[:2])
            raw_inputs.append((rgb, valid_depth))

        if self._perceive_fn is not None:
            with self._lock:
                per_frame, stats = self._perceive_fn(observation_id, raw_inputs)
        else:
            if not self._loaded:
                self.load()
            assert self._frontend is not None
            with self._lock:
                per_frame, stats = self._frontend.perceive_raw(
                    observation_id, raw_inputs
                )

        normalized_frames: list[list[dict[str, Any]]] = []
        for recognized in per_frame:
            regions: list[dict[str, Any]] = []
            for region in recognized:
                mask = np.ascontiguousarray(region["valid_mask"], dtype=bool)
                box = region.get("box_xyxy")
                if box is None:
                    box = mask_to_box_xyxy(mask)
                regions.append(
                    {
                        "score": float(region["score"]),
                        "valid_mask": mask,
                        "box_xyxy": [float(v) for v in box]
                        if box is not None
                        else None,
                        "label": dict(region["label"]),
                        "matching": dict(region.get("matching", {})),
                        "image_sector": dict(
                            region.get("image_sector") or image_sector(mask)
                        ),
                    }
                )
            normalized_frames.append(regions)
        return {
            "observation_id": observation_id,
            "frames": normalized_frames,
            "stats": dict(stats),
        }

    def segment(
        self,
        image: Any,
        *,
        text_prompt: str | None = None,
        point_xy: list[float] | tuple[float, float] | None = None,
        min_score: float = 0.2,
    ) -> dict[str, Any]:
        """Segment one target using unified ``point_xy = [x, y]`` or ``text_prompt``."""
        has_text = isinstance(text_prompt, str) and bool(text_prompt.strip())
        has_point = point_xy is not None
        if has_text == has_point:
            raise ValueError("provide exactly one of text_prompt or point_xy")
        score_thresh = float(min_score)
        if not 0.0 <= score_thresh <= 1.0:
            raise ValueError("min_score must be between 0 and 1")

        rgb = decode_image_rgb(image)
        height, width = int(rgb.shape[0]), int(rgb.shape[1])

        col_idx: int | None = None
        row_idx: int | None = None
        if has_point:
            if not isinstance(point_xy, (list, tuple)) or len(point_xy) != 2:
                raise ValueError("point_xy must be [x, y]")
            x_val, y_val = float(point_xy[0]), float(point_xy[1])
            col_idx = int(round(x_val))
            row_idx = int(round(y_val))
            if not (0 <= col_idx < width and 0 <= row_idx < height):
                raise ValueError(
                    f"point_xy {list(point_xy)} is outside image bounds "
                    f"[{width}, {height}]"
                )

        perceived = self.perceive(
            observation_id="segment-single",
            frames=[{"rgb": rgb}],
        )
        regions = perceived["frames"][0]
        chosen: dict[str, Any] | None = None
        if has_point:
            assert col_idx is not None and row_idx is not None
            containing: list[tuple[int, float, dict[str, Any]]] = []
            for region in regions:
                mask = region["valid_mask"]
                score = float(region["score"])
                if score < score_thresh:
                    continue
                if bool(mask[row_idx, col_idx]):
                    containing.append((int(mask.sum()), -score, region))
            if containing:
                containing.sort(key=lambda item: (item[0], item[1]))
                chosen = containing[0][2]
        else:
            prompt_lower = text_prompt.strip().lower()  # type: ignore[union-attr]
            best_key: tuple[float, float] | None = None
            for region in regions:
                score = float(region["score"])
                if score < score_thresh:
                    continue
                label_cat = str(region["label"].get("category", "")).lower()
                label_desc = str(region["label"].get("description", "")).lower()
                matching = region.get("matching", {})
                top3 = matching.get("top3", [])
                top_cos = float(top3[0]["cosine"]) if top3 else 0.0
                neg_cos = float(matching.get("negative_max_cosine", 0.0))
                text_hit = (
                    1.0
                    if prompt_lower in label_cat or prompt_lower in label_desc
                    else 0.0
                )
                key = (text_hit, top_cos - neg_cos + score)
                if text_hit > 0.0 or top_cos > neg_cos:
                    if best_key is None or key > best_key:
                        best_key = key
                        chosen = region

        if chosen is None:
            return {
                "found": False,
                "score": None,
                "box_xyxy": None,
                "mask": None,
                "mask_shape": None,
                "reason": "no matching segmenter mask",
            }
        mask = chosen["valid_mask"]
        box = chosen.get("box_xyxy") or mask_to_box_xyxy(mask)
        return {
            "found": True,
            "score": float(chosen["score"]),
            "box_xyxy": [float(v) for v in box] if box is not None else None,
            "mask": mask,
            "mask_shape": [height, width],
            "reason": None,
        }
