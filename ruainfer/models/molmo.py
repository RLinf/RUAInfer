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

import asyncio
import base64
import hashlib
import io
import json
import logging
import os
import re
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np

from ruainfer.core.config import ModelConfig
from ruainfer.core.roles import ModelRole
from ruainfer.models.base import ModelAdapter
from ruainfer.models.registry import register_adapter

logger = logging.getLogger("ruainfer.models.molmo")

_COORDS = re.compile(r"<(?:point|points)\b[^>]*\bcoords=[\"']([^\"']+)[\"']", re.I)
_POINT = re.compile(r"[0-9]+[ \t]+([0-9]{3,4})[ \t]+([0-9]{3,4})")
_SINGLE_POINT = re.compile(r"(?:1[ \t]+)?[0-9]+[ \t]+([0-9]{3,4})[ \t]+([0-9]{3,4})")
_SURFACE_POINT = re.compile(r"\s*([0-9]+)\s+([0-9]{1,4})\s+([0-9]{1,4})\s*")
_POINT_STOP_STRINGS = ['">', "'>", "</points>", "</point>", "/>"]

SURFACE_PROMPT_VERSION = "ruainfer.surface_point_prompt.v1"
GroundMode = Literal["point", "manipulation", "native", "surface"]


class MolmoSpecWorkerExtension:
    """vLLM worker extension adding lossless Molmo2 point-template proposals onto NgramProposer.

    Every Molmo2 point coordinate response has the exact 16-token Qwen3 structure:
      [27('<'), 7706('points'), 23897(' coords'), 428('="'), 16('1'), 220(' '),
       16('1'), 220(' '), d1, d2, d3, 220(' '), d4, d5, d6, 755('">')]
    Proposing the 7-token header after '<', ' ' after 3 X digits, and '">' after 3 Y digits
    cuts decode steps from 16 -> ~7 with 0.00 px accuracy loss (exact greedy verification).
    """

    _POINT_PREFIX = [7706, 23897, 428, 16, 220, 16, 220]
    _DIGITS = frozenset(range(15, 25))

    def __new__(cls, **kwargs: Any) -> "MolmoSpecWorkerExtension":
        inst = super().__new__(cls)
        cls._patch_ngram_proposer()
        return inst

    @classmethod
    def _patch_ngram_proposer(cls) -> None:
        from vllm.v1.spec_decode.ngram_proposer import NgramProposer

        if getattr(NgramProposer, "_rpent_molmo_point_patched", False):
            return

        prefix = cls._POINT_PREFIX
        digits = cls._DIGITS

        def propose(
            self: Any,
            num_speculative_tokens: int,
            sampled_token_ids: list[list[int]],
            num_tokens_no_spec: np.ndarray,
            token_ids_cpu: np.ndarray,
            slot_mappings: Any = None,
        ) -> list[list[int]]:
            drafts: list[list[int]] = []
            for i, sampled_ids in enumerate(sampled_token_ids):
                if not sampled_ids:
                    drafts.append([])
                    continue
                n = int(num_tokens_no_spec[i])
                if n <= 0 or n >= self.max_model_len:
                    drafts.append([])
                    continue
                last = int(token_ids_cpu[i, n - 1])
                if last == 27:  # '<'
                    drafts.append(prefix[:num_speculative_tokens])
                elif (
                    n >= 5
                    and int(token_ids_cpu[i, n - 5]) == 16
                    and int(token_ids_cpu[i, n - 4]) == 220
                    and int(token_ids_cpu[i, n - 3]) in digits
                    and int(token_ids_cpu[i, n - 2]) in digits
                    and last in digits
                ):
                    drafts.append([220])
                elif (
                    n >= 4
                    and int(token_ids_cpu[i, n - 4]) == 220
                    and (n < 5 or int(token_ids_cpu[i, n - 5]) != 16)
                    and int(token_ids_cpu[i, n - 3]) in digits
                    and int(token_ids_cpu[i, n - 2]) in digits
                    and last in digits
                ):
                    drafts.append([755])
                else:
                    drafts.append([])
            return drafts

        NgramProposer.propose = propose  # type: ignore[method-assign]
        NgramProposer._rpent_molmo_point_patched = True  # type: ignore[attr-defined]
        logger.info(
            "Installed MolmoSpecWorkerExtension lossless point-template proposer"
        )


class _VllmMolmoBackend:
    """Thread-safe async vLLM V1 runner for Molmo2 (supports NVFP4 + point_ngram)."""

    def __init__(
        self,
        checkpoint: str,
        *,
        quantization: str = "none",
        gpu_memory_utilization: float = 0.14,
        max_model_len: int = 4096,
        max_num_seqs: int = 8,
        mm_processor_cache_gb: float = 2.0,
        speculative_method: str | None = None,
        num_speculative_tokens: int = 7,
        prompt_lookup_max: int = 3,
        prompt_lookup_min: int = 2,
        enforce_eager: bool = False,
        local_files_only: bool = True,
        trust_remote_code: bool = True,
        max_image_cache: int = 32,
        warmup: bool = True,
    ) -> None:
        self.checkpoint = self._resolve_checkpoint(checkpoint, quantization)
        self.quantization = quantization
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.max_model_len = int(max_model_len)
        self.max_num_seqs = int(max_num_seqs)
        self.mm_processor_cache_gb = float(mm_processor_cache_gb)
        self.speculative_method = speculative_method
        self.num_speculative_tokens = int(num_speculative_tokens or 7)
        self.prompt_lookup_max = int(prompt_lookup_max or 3)
        self.prompt_lookup_min = int(prompt_lookup_min or 2)
        self.enforce_eager = bool(enforce_eager)
        self.local_files_only = bool(local_files_only)
        self.trust_remote_code = bool(trust_remote_code)

        self._image_cache_max = max(1, int(max_image_cache))
        self._image_cache: OrderedDict[str, tuple[Any, int, int]] = OrderedDict()
        self._image_cache_lock = threading.Lock()

        self._prompt_prefix, self._prompt_suffix = self._resolve_chat_wrapper(
            self.checkpoint,
            local_files_only=self.local_files_only,
            trust_remote_code=self.trust_remote_code,
        )

        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._init_error: BaseException | None = None
        self._engine: Any = None
        self._thread = threading.Thread(
            target=self._run_loop, name="ruainfer-molmo-vllm", daemon=True
        )
        self._thread.start()
        self._ready.wait()
        if self._init_error is not None:
            raise RuntimeError(
                f"failed to initialize Molmo vLLM engine: {self._init_error}"
            ) from self._init_error

        if warmup:
            self._warmup()

    @staticmethod
    def _resolve_checkpoint(checkpoint: str, quantization: str) -> str:
        qmode = (quantization or "none").lower()
        p = Path(checkpoint)
        if qmode in {"nvfp4", "w4a16_nvfp4"}:
            cfg_path = p / "config.json"
            has_qcfg = False
            if cfg_path.is_file():
                try:
                    has_qcfg = "quantization_config" in json.loads(cfg_path.read_text())
                except Exception:
                    has_qcfg = False
            if not has_qcfg:
                sibling = Path(str(p).rstrip("/") + "-NVFP4")
                if (sibling / "config.json").is_file():
                    logger.info("Auto-resolved Molmo2 NVFP4 checkpoint: %s", sibling)
                    return str(sibling)
        return checkpoint

    @staticmethod
    def _has_serialized_quant_config(checkpoint: str) -> bool:
        cfg_path = Path(checkpoint) / "config.json"
        if not cfg_path.is_file():
            return False
        try:
            return "quantization_config" in json.loads(cfg_path.read_text())
        except Exception:
            return False

    @staticmethod
    def _resolve_chat_wrapper(
        checkpoint: str,
        *,
        local_files_only: bool = True,
        trust_remote_code: bool = True,
    ) -> tuple[str, str]:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                checkpoint,
                trust_remote_code=trust_remote_code,
                local_files_only=local_files_only,
            )
            sentinel = "__RUAINFER_MOLMO_PROMPT_SENTINEL__"
            rendered = tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": sentinel},
                            {"type": "image"},
                        ],
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            if sentinel in rendered:
                prefix, suffix = rendered.split(sentinel, 1)
                return prefix, suffix
        except Exception as exc:
            logger.warning("Falling back to default Molmo2 chat wrapper (%s)", exc)
        return "<|image|><|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"

    def _build_engine_args(self) -> Any:
        from vllm.engine.arg_utils import AsyncEngineArgs

        kwargs: dict[str, Any] = {
            "model": self.checkpoint,
            "trust_remote_code": self.trust_remote_code,
            "dtype": "bfloat16",
            "tensor_parallel_size": 1,
            "max_model_len": self.max_model_len,
            "max_num_seqs": self.max_num_seqs,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "enable_prefix_caching": True,
            "mm_processor_cache_gb": self.mm_processor_cache_gb,
            "limit_mm_per_prompt": {"image": 1, "video": 0},
            "enforce_eager": self.enforce_eager,
            "disable_log_stats": True,
            "seed": 0,
        }
        if not self.enforce_eager:
            sizes = [s for s in (1, 2, 4, 8, 16) if s <= max(self.max_num_seqs, 8)]
            kwargs["compilation_config"] = {
                "cudagraph_mode": "FULL_AND_PIECEWISE",
                "cudagraph_capture_sizes": sizes,
            }

        qmode = (self.quantization or "none").lower()
        has_serialized = self._has_serialized_quant_config(self.checkpoint)
        if has_serialized:
            pass
        elif qmode in {"fp8", "fp8_hybrid"}:
            kwargs["quantization"] = "fp8"
        elif qmode in {"nvfp4", "w4a16_nvfp4"}:
            raise ValueError(
                f"quantization={self.quantization!r} requires a pre-exported "
                f"NVFP4 checkpoint (not found at {self.checkpoint})"
            )
        elif qmode not in {"none", "bf16", ""}:
            raise ValueError(
                f"unsupported Molmo quantization mode: {self.quantization}"
            )

        if self.speculative_method and self.speculative_method.lower() not in {
            "none",
            "off",
        }:
            sm = self.speculative_method.lower()
            if sm == "ngram":
                kwargs["speculative_config"] = {
                    "method": "ngram",
                    "num_speculative_tokens": self.num_speculative_tokens or 5,
                    "prompt_lookup_max": self.prompt_lookup_max or 4,
                    "prompt_lookup_min": self.prompt_lookup_min or 2,
                }
            elif sm == "point_ngram":
                kwargs["speculative_config"] = {
                    "method": "ngram",
                    "num_speculative_tokens": self.num_speculative_tokens or 7,
                    "prompt_lookup_max": self.prompt_lookup_max or 3,
                    "prompt_lookup_min": self.prompt_lookup_min or 2,
                }
                kwargs["worker_extension_cls"] = (
                    f"{MolmoSpecWorkerExtension.__module__}.{MolmoSpecWorkerExtension.__qualname__}"
                )
            elif sm == "suffix":
                kwargs["speculative_config"] = {
                    "method": "suffix",
                    "num_speculative_tokens": self.num_speculative_tokens or 6,
                }
            else:
                raise ValueError(
                    f"unsupported Molmo speculative method: {self.speculative_method}"
                )

        return AsyncEngineArgs(**kwargs)

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            os.environ.pop("RPENT_DEPLOY_KERNELS", None)
            from vllm.v1.engine.async_llm import AsyncLLM

            engine_args = self._build_engine_args()
            self._engine = AsyncLLM.from_engine_args(engine_args)
        except BaseException as exc:
            self._init_error = exc
            self._ready.set()
            return
        self._ready.set()
        self._loop.run_forever()

    def _warmup(self) -> None:
        try:
            from PIL import Image

            dummy = Image.new("RGB", (512, 512), color=(128, 128, 128))
            buf = io.BytesIO()
            dummy.save(buf, format="PNG")
            raw = buf.getvalue()
            warm_uuid = f"__warmup_{hashlib.sha256(raw).hexdigest()[:12]}"
            for w_prompt in (
                "Point to the visible object surface away from edges. Return one point only.",
                "Point to the visible target object surface in this robot camera image, away from edges and occlusions. Return one point only.",
            ):
                fut = asyncio.run_coroutine_threadsafe(
                    self._generate_async(
                        dummy,
                        warm_uuid,
                        w_prompt,
                        16,
                        point_only=True,
                        skip_special_tokens=False,
                    ),
                    self._loop,
                )
                _ = fut.result(timeout=120.0)
            logger.info("Molmo2 vLLM startup warmup completed")
        except Exception as exc:
            logger.warning("Molmo2 startup warmup skipped (%s)", exc)

    def _cache_pil(self, image: Any) -> tuple[Any, str]:
        from PIL import Image

        if isinstance(image, np.ndarray):
            arr = np.ascontiguousarray(image, dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"expected HxWx3 RGB array, got {arr.shape}")
            h = hashlib.blake2b(digest_size=16)
            h.update(f"{arr.shape[0]}x{arr.shape[1]}x{arr.shape[2]}:".encode("ascii"))
            h.update(memoryview(arr))
            digest = h.hexdigest()
            with self._image_cache_lock:
                cached = self._image_cache.get(digest)
                if cached is not None:
                    self._image_cache.move_to_end(digest)
                    return cached[0], digest
            pil_img = Image.fromarray(arr, mode="RGB")
            w, height = pil_img.size
        else:
            pil_img = (
                image.convert("RGB")
                if getattr(image, "mode", "RGB") != "RGB"
                else image
            )
            w, height = pil_img.size
            h = hashlib.blake2b(digest_size=16)
            h.update(f"pil:{w}x{height}:".encode("ascii"))
            h.update(pil_img.tobytes())
            digest = h.hexdigest()
            with self._image_cache_lock:
                cached = self._image_cache.get(digest)
                if cached is not None:
                    self._image_cache.move_to_end(digest)
                    return cached[0], digest
        with self._image_cache_lock:
            self._image_cache[digest] = (pil_img, w, height)
            self._image_cache.move_to_end(digest)
            while len(self._image_cache) > self._image_cache_max:
                self._image_cache.popitem(last=False)
        return pil_img, digest

    async def _generate_async(
        self,
        image: Any,
        image_uuid: str,
        prompt: str,
        max_new_tokens: int,
        *,
        point_only: bool = False,
        skip_special_tokens: bool = False,
    ) -> str:
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        full_prompt = f"{self._prompt_prefix}{prompt}{self._prompt_suffix}"
        vllm_input: dict[str, Any] = {
            "prompt": full_prompt,
            "multi_modal_data": {"image": image},
            "multi_modal_uuids": {"image": image_uuid},
        }
        sp_kwargs: dict[str, Any] = {
            "temperature": 0.0,
            "max_tokens": min(int(max_new_tokens), 28)
            if point_only
            else int(max_new_tokens),
            "skip_special_tokens": bool(skip_special_tokens),
            "output_kind": RequestOutputKind.FINAL_ONLY,
        }
        if point_only:
            sp_kwargs["stop"] = _POINT_STOP_STRINGS
            sp_kwargs["include_stop_str_in_output"] = True

        sampling_params = SamplingParams(**sp_kwargs)
        request_id = f"molmo-{uuid.uuid4().hex}"
        final_output = None
        async for out in self._engine.generate(vllm_input, sampling_params, request_id):
            final_output = out
        if final_output is None or not final_output.outputs:
            return ""
        return str(final_output.outputs[0].text)

    def generate(
        self,
        image: Any,
        prompt: str,
        max_new_tokens: int,
        *,
        point_only: bool = False,
        skip_special_tokens: bool = False,
    ) -> str:
        pil_img, digest = self._cache_pil(image)
        fut = asyncio.run_coroutine_threadsafe(
            self._generate_async(
                pil_img,
                digest,
                prompt,
                max_new_tokens,
                point_only=point_only,
                skip_special_tokens=skip_special_tokens,
            ),
            self._loop,
        )
        return fut.result()

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.shutdown()
            except Exception:
                pass
            self._engine = None
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)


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
        self._vllm: _VllmMolmoBackend | None = None
        self._torch: Any = None
        self._model: Any = None
        self._processor: Any = None
        self._lock = threading.Lock()
        if generate_fn is not None:
            self._loaded = True

    def load(self) -> None:
        """Lazily load Molmo2 on GPU via vLLM or PyTorch/Transformers."""
        if self._loaded:
            return
        max_crops = self.config.engine_args.get("max_crops")
        checkpoint = prepare_max_crops_overlay(self.model_id, max_crops)
        local_only = bool(self.config.engine_args.get("local_files_only", True))
        # transformers>=5 ships Molmo2 natively and rejects the checkpoint's 4.x remote code.
        remote_code = bool(self.config.engine_args.get("trust_remote_code", True))

        if (self.config.engine or "").lower() == "vllm":
            spec_cfg = self.config.speculative
            spec_method = spec_cfg.method if spec_cfg.enabled else None
            spec_extra = spec_cfg.extra or {}
            qmode = self.config.quantization.method or "none"
            self._vllm = _VllmMolmoBackend(
                checkpoint,
                quantization=qmode,
                gpu_memory_utilization=float(
                    self.config.gpu_memory_utilization or 0.14
                ),
                max_model_len=int(self.config.max_model_len or 4096),
                max_num_seqs=int(self.config.max_num_seqs or 8),
                mm_processor_cache_gb=float(
                    self.config.engine_args.get("mm_processor_cache_gb", 2.0)
                ),
                speculative_method=spec_method,
                num_speculative_tokens=int(spec_cfg.num_speculative_tokens or 7),
                prompt_lookup_max=int(spec_extra.get("prompt_lookup_max", 3)),
                prompt_lookup_min=int(spec_extra.get("prompt_lookup_min", 2)),
                enforce_eager=not bool(self.config.enable_cuda_graph),
                local_files_only=local_only,
                trust_remote_code=remote_code,
            )
            self._loaded = True
            return

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from transformers.processing_utils import ProcessorMixin

        if not torch.cuda.is_available():
            raise RuntimeError("MolmoAdapter requires a CUDA-capable GPU")

        orig_proc_init = ProcessorMixin.__init__

        def _compat_proc_init(self_proc: Any, *args: Any, **kwargs: Any) -> Any:
            valid = set(getattr(self_proc, "attributes", ())) | {
                "chat_template",
                "audio_tokenizer",
            }
            filtered = {k: v for k, v in kwargs.items() if k in valid}
            return orig_proc_init(self_proc, *args, **filtered)

        ProcessorMixin.__init__ = _compat_proc_init  # type: ignore[method-assign]
        try:
            self._processor = AutoProcessor.from_pretrained(
                checkpoint, trust_remote_code=remote_code, local_files_only=local_only
            )
        finally:
            ProcessorMixin.__init__ = orig_proc_init  # type: ignore[method-assign]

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

    def close(self) -> None:
        if self._vllm is not None:
            self._vllm.close()
            self._vllm = None
        self._loaded = False

    def _run_generate(
        self,
        image: Any,
        prompt: str,
        max_tokens: int,
        *,
        skip_special_tokens: bool = False,
        point_only: bool = False,
    ) -> str:
        if self._generate_fn is not None:
            return str(
                self._generate_fn(image, prompt, max_tokens, skip_special_tokens)
            )
        if not self._loaded:
            self.load()
        if self._vllm is not None:
            return self._vllm.generate(
                image,
                prompt,
                max_tokens,
                point_only=point_only,
                skip_special_tokens=skip_special_tokens,
            )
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
        answer = self._run_generate(
            img_obj, prompt, 48, skip_special_tokens=False, point_only=True
        )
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
            point_only=False,
        )
        norm_point = (
            [float(point_xy[0]), float(point_xy[1])] if point_xy is not None else None
        )
        return {
            "answer": answer,
            "verified": _is_verified_answer(answer, cleaned),
            "point_xy": norm_point,
        }
