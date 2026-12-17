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

import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ruainfer.core.config import ModelConfig
from ruainfer.core.roles import ModelRole
from ruainfer.media.image_io import decode_image_rgb
from ruainfer.models.base import ModelAdapter
from ruainfer.models.perception_common import (
    DEFAULT_ALLOWED_CATEGORIES,
    NEGATIVE_PROMPTS,
    accepted_label,
    decode_bool_mask,
    encode_bool_mask,
    filter_and_cap_regions,
    image_sector,
    mask_to_box_xyxy,
    rank_regions,
    region_crops,
    validate_vocabulary,
)
from ruainfer.models.registry import register_adapter


def _negative_prompts(args: dict[str, Any]) -> list[str]:
    prompts = args.get("negative_prompts", NEGATIVE_PROMPTS)
    if (
        not isinstance(prompts, (list, tuple))
        or not prompts
        or not all(isinstance(prompt, str) and prompt.strip() for prompt in prompts)
    ):
        raise ValueError(
            "negative_prompts must be a non-empty sequence of non-blank strings"
        )
    return list(prompts)


__all__ = [
    "DEFAULT_ALLOWED_CATEGORIES",
    "FastPerceptionAdapter",
    "NEGATIVE_PROMPTS",
    "accepted_label",
    "decode_bool_mask",
    "decode_image_rgb",
    "encode_bool_mask",
    "image_sector",
    "mask_to_box_xyxy",
    "rank_regions",
    "region_crops",
    "validate_vocabulary",
]


def _region_options(args: dict[str, Any]) -> tuple[bool, int]:
    include = args.get("include_unknown", True)
    limit = args.get("max_regions_per_frame", 0)
    if not isinstance(include, bool):
        raise ValueError("include_unknown must be a boolean")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("max_regions_per_frame must be a non-negative integer")
    return include, limit


class _PyTorchRegionFrontend:
    """Lazy PyTorch FastSAM-x + SigLIP2 frontend."""

    def __init__(self, config: ModelConfig) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor
        from ultralytics import FastSAM

        args = config.engine_args
        detector_ckpt = str(args.get("detector_checkpoint") or config.model_id)
        matcher_ckpt = str(
            args.get("matcher_checkpoint") or args.get("siglip_checkpoint") or ""
        )
        local_only = bool(args.get("local_files_only", True))
        if local_only and (
            not Path(detector_ckpt).is_file() or not Path(matcher_ckpt).is_dir()
        ):
            raise ValueError(
                "FastPerceptionAdapter requires valid local detector_checkpoint "
                "file and matcher_checkpoint directory "
                f"(got {detector_ckpt!r}, {matcher_ckpt!r}; set local_files_only: false "
                "in engine_args to opt into remote download)"
            )
        vocab = validate_vocabulary(
            args.get("allowed_categories", DEFAULT_ALLOWED_CATEGORIES)
        )
        assert vocab is not None
        negatives = _negative_prompts(args)
        self.device = str(
            args.get("device") or ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self.max_mask_area_ratio, self.mask_nms_iou = _mask_options(args)
        self.image_size = int(args.get("image_size", 640))
        self.proposal_confidence = float(args.get("proposal_confidence", 0.4))
        self.max_proposals = int(args.get("max_proposals", 100))
        self.min_mask_pixels = int(args.get("min_mask_pixels", 24))
        self.label_policy = str(args.get("label_policy", "negative_only"))
        self.reject_margin = float(args.get("reject_margin", 0.02))
        self.include_unknown, self.max_regions_per_frame = _region_options(args)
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
        prompts = [f"a photo of a {label}." for label in self.labels] + negatives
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
            proposals.append(
                _select_masks(kept, self.max_mask_area_ratio, self.mask_nms_iou)
            )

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
            per_frame.append(
                filter_and_cap_regions(
                    recognized,
                    include_unknown=self.include_unknown,
                    max_regions_per_frame=self.max_regions_per_frame,
                )
            )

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
        args = self.config.engine_args
        if "include_unknown" in args or "max_regions_per_frame" in args:
            include, limit = _region_options(args)
            base.update(include_unknown=include, max_regions_per_frame=limit)
        vocab = list(
            self.config.engine_args.get(
                "allowed_categories", DEFAULT_ALLOWED_CATEGORIES
            )
        )
        if "negative_prompts" in self.config.engine_args:
            base["negative_prompts"] = _negative_prompts(self.config.engine_args)
        base.update(
            {
                "allowed_categories": vocab,
                "label_policy": str(
                    self.config.engine_args.get("label_policy", "negative_only")
                ),
                "image_size": int(self.config.engine_args.get("image_size", 640)),
            }
        )
        if (
            "max_mask_area_ratio" in self.config.engine_args
            or "mask_nms_iou" in self.config.engine_args
        ):
            area, iou = _mask_options(self.config.engine_args)
            base.update(max_mask_area_ratio=area, mask_nms_iou=iou)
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


def _mask_options(args: dict[str, Any]) -> tuple[float, float]:
    area = args.get("max_mask_area_ratio", 1.0)
    iou = args.get("mask_nms_iou", 1.0)
    for key, value in (("max_mask_area_ratio", area), ("mask_nms_iou", iou)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{key} must be a number between 0 and 1")
    if area == 0:
        raise ValueError("max_mask_area_ratio must be positive")
    return area, iou


def _select_masks(
    proposals: list[tuple[np.ndarray, float, np.ndarray]],
    area_ratio: float,
    iou_threshold: float,
) -> list[tuple[np.ndarray, float, np.ndarray]]:
    """Filter raw masks before cropping, preserving the associated depth masks."""
    if area_ratio == iou_threshold == 1:
        return proposals
    candidates = []
    for proposal in proposals:
        mask = proposal[0]
        area = int(mask.sum())
        if area <= area_ratio * mask.size:
            candidates.append((proposal, area))
    if iou_threshold == 1:
        return [p for p, _ in candidates]
    candidates.sort(key=lambda item: item[0][1], reverse=True)
    kept = []
    for proposal, area in candidates:
        for other, other_area in kept:
            intersection = int((proposal[0] & other[0]).sum())
            union = area + other_area - intersection
            if union and intersection / union > iou_threshold:
                break
        else:
            kept.append((proposal, area))
    return [p for p, _ in kept]
