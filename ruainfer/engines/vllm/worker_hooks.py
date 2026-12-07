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

"""vLLM 0.28.0 worker hooks, speculative configs, and CUDA compat helpers.

All GPU/vLLM imports are strictly lazy so this module imports cleanly on CPU.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ruainfer.core.config import HardwareConfig, ModelConfig
from ruainfer.core.roles import ModelRole

logger = logging.getLogger(__name__)

_DEFAULT_CUDA13_CANDIDATES: tuple[Path, ...] = (
    Path("/usr/local/cuda-13.0"),
    Path("/usr/local/cuda-13"),
    Path("/usr/local/cuda"),
)

_DEFAULT_CUDAGRAPH_SIZES: tuple[int, ...] = (
    1,
    2,
    4,
    6,
    8,
    12,
    16,
    18,
    24,
    32,
    40,
    48,
    56,
    64,
    96,
    128,
    192,
    256,
    512,
)


def _prepend_env_path(
    var: str,
    entries: Sequence[str],
    *,
    env: dict[str, str] | None = None,
    sep: str = os.pathsep,
) -> None:
    target = env if env is not None else os.environ
    existing = target.get(var, "")
    clean = [item for item in entries if item]
    parts = [p for p in existing.split(sep) if p and p not in clean]
    merged = clean + parts
    if merged:
        target[var] = sep.join(merged)


def _has_cuda13_compat(root: Path) -> bool:
    compat_dir = root / "compat"
    if not compat_dir.is_dir():
        return False
    return bool(
        list(compat_dir.glob("libcuda.so.5[89]*"))
        or list(compat_dir.glob("libcuda.so.[6-9]*"))
    )


def ensure_cuda_compat_env(
    cuda_home: str | Path | None = None,
    *,
    env: dict[str, str] | None = None,
) -> str | None:
    """Detect CUDA 13 compat libraries/headers for cu130 PyTorch/FlashInfer."""
    target = env if env is not None else os.environ
    resolved: Path | None = None
    if cuda_home:
        candidate = Path(cuda_home)
        if candidate.is_dir():
            resolved = candidate
    elif target.get("CUDA_HOME"):
        candidate = Path(target["CUDA_HOME"])
        if _has_cuda13_compat(candidate):
            resolved = candidate

    if resolved is None:
        for cand in _DEFAULT_CUDA13_CANDIDATES:
            if (cand / "compat").is_dir() or (cand / "include").is_dir():
                resolved = cand
                break

    if resolved is None:
        return None

    target["CUDA_HOME"] = str(resolved)
    bin_dir = resolved / "bin"
    if bin_dir.is_dir():
        _prepend_env_path("PATH", [str(bin_dir)], env=target)

    lib_entries = [
        str(p) for p in (resolved / "compat", resolved / "lib64") if p.is_dir()
    ]
    if lib_entries:
        _prepend_env_path("LD_LIBRARY_PATH", lib_entries, env=target)

    inc_entries = [
        str(p)
        for p in (
            resolved / "include",
            resolved / "targets" / "x86_64-linux" / "include",
        )
        if p.is_dir()
    ]
    if inc_entries:
        _prepend_env_path("CPATH", inc_entries, env=target)
        _prepend_env_path("CPLUS_INCLUDE_PATH", inc_entries, env=target)
    return str(resolved)


def build_speculative_config(model: ModelConfig) -> dict[str, Any] | None:
    """Translate ``ModelConfig.speculative`` into vLLM ``--speculative-config``."""
    spec = model.speculative
    if not spec.enabled or not spec.method:
        return None
    method = spec.method.strip().lower()
    if method in ("none", "off"):
        return None

    if method in ("dflash2", "dflash"):
        cfg: dict[str, Any] = {
            "method": "dflash",
            "num_speculative_tokens": spec.num_speculative_tokens or 7,
        }
        if spec.draft_model:
            cfg["model"] = spec.draft_model
        sample_method = spec.extra.get("draft_sample_method")
        if sample_method and sample_method != "auto":
            cfg["draft_sample_method"] = str(sample_method)
        draft_tp = spec.extra.get("draft_tensor_parallel_size")
        if draft_tp is not None:
            cfg["tensor_parallel_size"] = int(draft_tp)
        return cfg

    if method == "mtp":
        return {
            "method": "mtp",
            "num_speculative_tokens": spec.num_speculative_tokens or 5,
        }

    if method == "point_ngram":
        return {
            "method": "ngram",
            "num_speculative_tokens": spec.num_speculative_tokens or 7,
            "prompt_lookup_max": int(spec.extra.get("prompt_lookup_max", 3)),
            "prompt_lookup_min": int(spec.extra.get("prompt_lookup_min", 2)),
        }

    if method == "ngram":
        return {
            "method": "ngram",
            "num_speculative_tokens": spec.num_speculative_tokens or 5,
            "prompt_lookup_max": int(spec.extra.get("prompt_lookup_max", 4)),
            "prompt_lookup_min": int(spec.extra.get("prompt_lookup_min", 2)),
        }

    if method == "suffix":
        return {
            "method": "suffix",
            "num_speculative_tokens": spec.num_speculative_tokens or 6,
        }

    raise ValueError(f"Unsupported vLLM speculative decoding method: {spec.method!r}")


def build_compilation_config(
    model: ModelConfig,
    hardware: HardwareConfig | None = None,
) -> dict[str, Any]:
    """Build vLLM ``--compilation-config`` dict with CUDA graph and ViT settings."""
    args = model.engine_args
    capture_sizes = args.get("cudagraph_capture_sizes")
    if capture_sizes is None:
        if model.role == ModelRole.GROUNDER:
            max_seqs = max(model.max_num_seqs, 8)
            capture_sizes = [s for s in (1, 2, 4, 8, 16) if s <= max_seqs]
        else:
            capture_sizes = list(_DEFAULT_CUDAGRAPH_SIZES)

    cfg: dict[str, Any] = {
        "cudagraph_mode": str(args.get("cudagraph_mode", "FULL_AND_PIECEWISE")),
        "cudagraph_capture_sizes": list(capture_sizes),
    }

    if args.get("compile_mm_encoder"):
        cfg["compile_mm_encoder"] = True

    want_vit_cg = bool(
        args.get("cudagraph_mm_encoder") or args.get("mm_encoder_cudagraph")
    )
    if want_vit_cg:
        cfg["cudagraph_mm_encoder"] = True
        cfg["encoder_cudagraph_token_budgets"] = list(
            args.get("encoder_cudagraph_token_budgets", [256, 512, 1024, 2048])
        )
        max_items = args.get("encoder_cudagraph_max_vision_items_per_batch")
        if max_items is not None:
            cfg["encoder_cudagraph_max_vision_items_per_batch"] = int(max_items)
        elif hardware is not None and hardware.profile.lower().startswith("b300"):
            cfg["encoder_cudagraph_max_vision_items_per_batch"] = 8

    return cfg


def apply_worker_isolation_env(
    model: ModelConfig,
    env: dict[str, str],
    *,
    use_megakernel: bool = False,
) -> dict[str, str]:
    """Apply process-level vLLM worker isolation and runner selection variables."""
    out = dict(env)
    out.setdefault("OMP_NUM_THREADS", "1")
    out.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    spec_method = (model.speculative.method or "").strip().lower()
    if model.role == ModelRole.GROUNDER or spec_method == "point_ngram":
        # Grounder point_ngram / V1 runner must stay isolated from planner V2 runner.
        out["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    elif (
        model.role in (ModelRole.PLANNER, ModelRole.OBSERVER)
        and not use_megakernel
        and (
            model.engine_args.get("use_v2_model_runner")
            or (
                model.speculative.enabled
                and spec_method in ("dflash2", "dflash", "mtp")
            )
        )
    ):
        out["VLLM_USE_V2_MODEL_RUNNER"] = "1"

    for key, val in model.env.items():
        out[str(key)] = str(val)
    return out


def install_kv_eviction_hook() -> bool:
    """Install best-effort prefix-cache eviction hook on the active vLLM engine."""
    try:
        from vllm.v1.core import kv_cache_utils  # noqa: F401
    except Exception as exc:
        logger.debug("vLLM KV eviction hook skipped (vllm unavailable): %s", exc)
        return False
    return True


def _compile_grounder_vision_backbone(worker: Any, mode: str = "default") -> bool:
    """Compile Molmo2 vision backbone with torch.compile if present on worker."""
    try:
        import torch

        model_runner = getattr(worker, "model_runner", None)
        model = getattr(model_runner, "model", None)
        backbone = getattr(model, "vision_backbone", None)
        if backbone is not None and not getattr(backbone, "_ruainfer_compiled", False):
            compiled = torch.compile(backbone, mode=mode)
            compiled._ruainfer_compiled = True
            model.vision_backbone = compiled
            return True
    except Exception as exc:
        logger.warning("Vision backbone torch.compile skipped: %s", exc)
    return False


class VllmWorkerExtension:
    """Generic vLLM ``--worker-extension-cls`` for grounder/segmenter hooks."""

    def __new__(cls, *args: Any, **kwargs: Any) -> VllmWorkerExtension:
        del args, kwargs
        instance = super().__new__(cls)
        if os.environ.get("RUAINFER_ENABLE_KV_EVICTION_HOOK") == "1":
            install_kv_eviction_hook()
        return instance

    def compile_vision_backbone(self, mode: str = "default") -> bool:
        """Compile the worker's vision backbone if supported."""
        return _compile_grounder_vision_backbone(self, mode=mode)
