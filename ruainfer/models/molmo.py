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

"""Molmo / Molmo2 model adapter fulfilling the ``grounder`` role."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np

from ruainfer.core.config import ModelConfig
from ruainfer.core.roles import ModelRole
from ruainfer.models.base import ModelAdapter
from ruainfer.models.registry import register_adapter

_COORDS = re.compile(r"<(?:point|points)\b[^>]*\bcoords=[\"']([^\"']+)[\"']", re.I)
_POINT = re.compile(r"[0-9]+[ \t]+([0-9]{3,4})[ \t]+([0-9]{3,4})")
_SINGLE_POINT = re.compile(r"(?:1[ \t]+)?[0-9]+[ \t]+([0-9]{3,4})[ \t]+([0-9]{3,4})")
_SURFACE_POINT = re.compile(r"\s*([0-9]+)\s+([0-9]{1,4})\s+([0-9]{1,4})\s*")

SURFACE_PROMPT_VERSION = "ruainfer.surface_point_prompt.v1"
GroundMode = Literal["point", "manipulation", "native", "surface"]


def surface_point_prompt(query: str) -> str:
    """Wrap a localization query as a visible surface depth-measurement anchor."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("surface grounding requires a nonempty query")
    return (
        "Point to ONE visible surface point matching this localization request: "
        + query.strip()
        + " Select the requested part/region, not merely the object's visual center. "
        "The point is a depth-measurement anchor, NOT a final gripper pose or an "
        "empty-space waypoint. Do not add approach or height offsets. Do not "
        "substitute the rim, another object, or the robot for a hidden target. "
        "If the requested surface cannot be identified, return no point. "
        "Return one point only, or none. Do not claim collision safety."
    )


def grounding_prompt(query: str, *, mode: GroundMode = "manipulation") -> str:
    """Build the Molmo2 prompt for ``manipulation``, ``native``, or ``surface`` mode."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("ground requires a non-empty query")
    if mode in {"point", "manipulation"}:
        return (
            f"Point to {cleaned} in this robot camera image. Choose the final "
            "safe manipulation point yourself, on visible object surface and "
            "away from edges. Return one point only."
        )
    if mode == "native":
        return f"Point to {cleaned.rstrip('.')}."
    if mode == "surface":
        return surface_point_prompt(cleaned)
    raise ValueError(
        f"grounding mode must be manipulation, native, or surface; got {mode!r}"
    )


def identity_prompt(query: str | None, *, isolated: bool = False) -> str:
    """Build the visual verification prompt for a grounded candidate region."""
    if query is None and not isolated:
        return (
            "Read the visible packaging. What product is it? Give its product name "
            "and any brand or words you can make out. Use only this image. "
            "If the product cannot be identified, answer unknown."
        )
    if query is None:
        return (
            "What object is shown on the gray background? Give its specific common name "
            "in one short noun phrase. If its identity cannot be seen, answer unknown."
        )
    if isolated:
        return (
            f"Look at the isolated object on the gray background. Can you visually "
            f"identify it as {query}? Answer yes only if the visible appearance "
            "identifies the target. If it is a different object, too blurry, or "
            "ambiguous, answer no. Answer yes or no."
        )
    return (
        "The left image isolates a measured surface. The right shows the same "
        f"surface with its surroundings. Is this surface part of {query}? "
        "Use visible shape, color and context. Answer yes or no."
    )


def parse_surface_point(answer: str) -> tuple[float, float] | None:
    """Decode one single-image Molmo2 surface point in normalized ``[0, 1000]`` ``(x, y)``."""
    matches = list(_COORDS.finditer(answer))
    if len(matches) != 1:
        return None
    fields = matches[0].group(1).split()
    if len(fields) == 4 and fields.pop(0) != "1":
        return None
    point = _SURFACE_POINT.fullmatch(" ".join(fields))
    if point is None:
        return None
    x, y = float(point.group(2)), float(point.group(3))
    if not (0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0):
        return None
    return x, y


def parse_point(
    answer: str, *, require_single: bool = False
) -> tuple[float, float] | None:
    """Decode Molmo2 coordinates in normalized ``[0, 1000]`` ``(x, y)`` = ``(col, row)``."""
    coords = list(_COORDS.finditer(answer))
    if not coords or (require_single and len(coords) != 1):
        return None
    point = (
        _SINGLE_POINT.fullmatch(coords[0].group(1).strip())
        if require_single
        else _POINT.search(coords[0].group(1))
    )
    if point is None:
        return None
    x, y = float(point.group(1)), float(point.group(2))
    if not (0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0):
        return None
    return x, y


def scale_normalized_point(
    normalized_xy: tuple[float, float],
    width: int,
    height: int,
    *,
    clamp: bool = False,
) -> list[float]:
    """Scale normalized ``[0, 1000]`` ``(x, y)`` to pixel ``[x, y]`` = ``[col, row]``."""
    if width <= 0 or height <= 0:
        raise ValueError(f"image dimensions must be positive, got {(width, height)}")
    x_norm, y_norm = normalized_xy
    x_px = (x_norm / 1000.0) * float(width)
    y_px = (y_norm / 1000.0) * float(height)
    if clamp:
        x_px = max(0.0, min(float(width - 1), x_px))
        y_px = max(0.0, min(float(height - 1), y_px))
    return [float(x_px), float(y_px)]


def prepare_max_crops_overlay(checkpoint: str, max_crops: int | None) -> str:
    """Create a zero-copy symlink overlay overriding ``preprocessor_config.json`` ``max_crops``."""
    if max_crops is None:
        return checkpoint
    if max_crops < 1:
        raise ValueError(f"max_crops must be >= 1, got {max_crops}")
    src = Path(checkpoint).resolve()
    preproc_path = src / "preprocessor_config.json"
    if not preproc_path.is_file():
        return checkpoint
    cfg = json.loads(preproc_path.read_text())
    if cfg.get("max_crops") == max_crops:
        return checkpoint
    overlay_root = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "ruainfer"
        / "molmo_overlays"
    )
    overlay = overlay_root / f"{src.name}_maxcrops{max_crops}"
    overlay.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name == "preprocessor_config.json":
            continue
        dst = overlay / item.name
        if dst.is_symlink():
            if dst.resolve() != item.resolve():
                dst.unlink()
                dst.symlink_to(item)
        elif not dst.exists():
            dst.symlink_to(item)
    cfg["max_crops"] = int(max_crops)
    tmp = overlay / f"preprocessor_config.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(cfg, indent=2) + "\n")
    tmp.replace(overlay / "preprocessor_config.json")
    return str(overlay)


def decode_image_input(image: Any) -> tuple[Any, int, int, str]:
    """Decode ``np.ndarray``, raw image ``bytes``, or base64 ``str`` into a PIL RGB image."""
    from PIL import Image

    if isinstance(image, np.ndarray):
        arr = np.ascontiguousarray(image, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"expected HxWx3 uint8 RGB ndarray, got {arr.shape}")
        digest = hashlib.sha256(
            f"{arr.shape[0]}x{arr.shape[1]}:".encode("ascii") + arr.tobytes()
        ).hexdigest()
        pil_img = Image.fromarray(arr, mode="RGB")
        return pil_img, int(arr.shape[1]), int(arr.shape[0]), digest

    if isinstance(image, (bytes, bytearray, memoryview)):
        raw = bytes(image)
    elif isinstance(image, str):
        raw = base64.b64decode(image, validate=True)
    else:
        raise ValueError(f"unsupported image input type: {type(image).__name__}")
    if not raw:
        raise ValueError("image payload is empty")
    digest = hashlib.sha256(raw).hexdigest()
    with Image.open(io.BytesIO(raw)) as src:
        pil_img = src.convert("RGB")
    w, h = pil_img.size
    return pil_img, int(w), int(h), digest


def _is_verified_answer(answer: str, query: str | None) -> bool:
    cleaned = answer.strip().lower()
    if query is None:
        return cleaned not in {"", "unknown", "no"}
    return cleaned.startswith("yes")


@register_adapter("molmo")
class MolmoAdapter(ModelAdapter):
    """Grounder adapter wrapping Molmo2 via vLLM, HuggingFace Transformers, or mock hook."""

    adapter_name = "molmo"
    supported_roles = frozenset({ModelRole.GROUNDER})
    default_capabilities = ("ground", "ground_surface", "verify")

    def __init__(
        self,
        config: ModelConfig,
        *,
        generate_fn: Callable[[Any, str, int, bool], str] | None = None,
    ) -> None:
        super().__init__(config)
        self._generate_fn = generate_fn
        self._torch: Any = None
        self._model: Any = None
        self._processor: Any = None
        self._lock = threading.Lock()
        if generate_fn is not None:
            self._loaded = True

    def load(self) -> None:
        """Lazily load Molmo2 on GPU via PyTorch/Transformers unless a custom hook is set."""
        if self._loaded:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("MolmoAdapter requires a CUDA-capable GPU")
        max_crops = self.config.engine_args.get("max_crops")
        checkpoint = prepare_max_crops_overlay(self.model_id, max_crops)
        local_only = bool(self.config.engine_args.get("local_files_only", True))
        # transformers>=5 ships Molmo2 natively and rejects the checkpoint's 4.x remote code.
        remote_code = bool(self.config.engine_args.get("trust_remote_code", True))
        self._processor = AutoProcessor.from_pretrained(
            checkpoint, trust_remote_code=remote_code, local_files_only=local_only
        )
        self._model = (
            AutoModelForImageTextToText.from_pretrained(
                checkpoint,
                trust_remote_code=remote_code,
                local_files_only=local_only,
                dtype=torch.bfloat16,
            )
            .to("cuda")
            .eval()
        )
        self._torch = torch
        self._loaded = True

    def _run_generate(
        self,
        image: Any,
        prompt: str,
        max_tokens: int,
        *,
        skip_special_tokens: bool = False,
    ) -> str:
        if self._generate_fn is not None:
            return str(
                self._generate_fn(image, prompt, max_tokens, skip_special_tokens)
            )
        if not self._loaded:
            self.load()
        inputs = self._processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image", "image": image},
                    ],
                }
            ],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        with self._lock, self._torch.inference_mode():
            generated = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
            )
        return str(
            self._processor.tokenizer.decode(
                generated[0, inputs["input_ids"].shape[1] :],
                skip_special_tokens=skip_special_tokens,
            )
        )

    @staticmethod
    def _unpack_image(image: Any) -> tuple[Any, int, int]:
        if isinstance(image, np.ndarray):
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"expected HxWx3 RGB array, got {image.shape}")
            return image, int(image.shape[1]), int(image.shape[0])
        pil_img, width, height, _ = decode_image_input(image)
        return pil_img, width, height

    def ground(
        self,
        image: Any,
        query: str,
        *,
        mode: GroundMode = "manipulation",
    ) -> dict[str, Any]:
        """Ground ``query`` in ``image`` and return unified ``point_xy = [x, y]``."""
        prompt = grounding_prompt(query, mode=mode)
        require_single = mode in {"native", "surface"}
        img_obj, width, height = self._unpack_image(image)
        answer = self._run_generate(img_obj, prompt, 48, skip_special_tokens=False)
        normalized = (
            parse_surface_point(answer)
            if mode == "surface"
            else parse_point(answer, require_single=require_single)
        )
        point_xy = (
            scale_normalized_point(normalized, width, height, clamp=require_single)
            if normalized is not None
            else None
        )
        return {
            "found": point_xy is not None,
            "point_xy": point_xy,
            "image_size": [width, height],
            "answer": answer,
            "mode": mode,
        }

    def verify(
        self,
        image: Any,
        query: str | None = None,
        *,
        point_xy: list[float] | tuple[float, float] | None = None,
        isolated: bool = False,
    ) -> dict[str, Any]:
        """Verify candidate identity in ``image`` against optional ``query``."""
        if query is not None and (not isinstance(query, str) or not query.strip()):
            raise ValueError("verification requires a nonempty query when provided")
        cleaned = query.strip() if query is not None else None
        img_obj, _, _ = self._unpack_image(image)
        max_tokens = (
            32 if cleaned is None and not isolated else 20 if cleaned is None else 8
        )
        answer = self._run_generate(
            img_obj,
            identity_prompt(cleaned, isolated=isolated),
            max_tokens,
            skip_special_tokens=True,
        )
        norm_point = (
            [float(point_xy[0]), float(point_xy[1])] if point_xy is not None else None
        )
        return {
            "answer": answer,
            "verified": _is_verified_answer(answer, cleaned),
            "point_xy": norm_point,
        }
