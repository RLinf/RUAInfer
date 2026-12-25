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

"""Pluggable SGLang engine backend slot (OpenAI HTTP / speculative serving)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import ClassVar

from ruainfer.core.config import HardwareConfig, ModelConfig
from ruainfer.core.errors import BackendNotInstalledError, ConfigError
from ruainfer.core.roles import ModelRole
from ruainfer.engines.base import EngineBackend, EngineLaunchSpec, _apply_mps_env
from ruainfer.engines.registry import register_engine


@register_engine("sglang")
class SGLangEngineBackend(EngineBackend):
    """Pluggable SGLang runtime slot for LLM/VLM roles."""

    name: ClassVar[str] = "sglang"
    supports_kv_eviction: ClassVar[bool] = True
    supports_speculative_decoding: ClassVar[bool] = True

    @classmethod
    def is_available(cls) -> bool:
        """Return whether ``sglang`` is installed in the current Python runtime."""
        return importlib.util.find_spec("sglang") is not None

    @classmethod
    def require_runtime(cls) -> None:
        """Raise ``BackendNotInstalledError`` with actionable install instructions."""
        if not cls.is_available():
            raise BackendNotInstalledError(
                "SGLang runtime ('sglang') is not installed. Install optional "
                "dependencies via `pip install 'ruainfer[sglang]'` or switch the "
                "model config `engine: vllm`."
            )

    def validate_config(
        self,
        model: ModelConfig,
        hardware: HardwareConfig | None = None,
    ) -> list[str]:
        """Validate ``ModelConfig`` for SGLang serving."""
        warnings: list[str] = []
        if model.role not in (ModelRole.PLANNER, ModelRole.OBSERVER):
            raise ConfigError(
                f"SGLang backend only supports planner/observer roles, "
                f"got {model.role.value!r}"
            )
        if (
            hardware is not None
            and hardware.max_gpus == 1
            and (len(model.gpus) > 1 or model.tensor_parallel_size > 1)
        ):
            raise ConfigError(
                f"hardware profile {hardware.profile!r} limits max_gpus=1, "
                f"got gpus={model.gpus}, tp={model.tensor_parallel_size}"
            )
        if not self.is_available():
            warnings.append(
                "sglang runtime is not installed locally; launch command generated "
                "for target SGLang environment"
            )
        return warnings

    def build_launch_spec(
        self,
        model: ModelConfig,
        hardware: HardwareConfig | None = None,
        *,
        python_executable: str | None = None,
        config_path: str | Path | None = None,
    ) -> EngineLaunchSpec:
        """Build an SGLang ``launch_server`` launch specification."""
        del config_path
        warnings = self.validate_config(model, hardware)
        py_bin = python_executable or sys.executable
        args = model.engine_args

        env: dict[str, str] = {"OMP_NUM_THREADS": "1"}
        if model.gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in model.gpus)
        _apply_mps_env(env, model, hardware)
        if args.get("enable_nccl_nvls"):
            env.setdefault("NCCL_NVLS_ENABLE", "1")
        if args.get("shared_expert_tp1"):
            env.setdefault("SGLANG_SHARED_EXPERT_TP1", "1")
        for key, val in model.env.items():
            env[str(key)] = str(val)

        cmd: list[str] = [
            py_bin,
            "-m",
            "sglang.launch_server",
            "--model-path",
            model.model_id,
            "--host",
            model.host,
            "--port",
            str(model.port),
            "--tp",
            str(model.tensor_parallel_size),
            "--dtype",
            model.dtype,
            "--mem-fraction-static",
            str(model.gpu_memory_utilization),
        ]
        served_name = args.get("served_model_name")
        if isinstance(served_name, str) and served_name.strip():
            cmd.extend(["--served-model-name", served_name.strip()])
        elif isinstance(served_name, (list, tuple)):
            for item in served_name:
                if isinstance(item, str) and item.strip():
                    cmd.extend(["--served-model-name", item.strip()])
                    break
        if model.data_parallel_size > 1:
            cmd.extend(["--dp", str(model.data_parallel_size)])
        if model.max_model_len is not None:
            cmd.extend(["--context-length", str(model.max_model_len)])
        if model.max_num_seqs:
            cmd.extend(["--max-running-requests", str(model.max_num_seqs)])
        if model.quantization.method:
            cmd.extend(["--quantization", model.quantization.method])
        if model.quantization.kv_cache_dtype not in ("auto", model.dtype):
            cmd.extend(["--kv-cache-dtype", model.quantization.kv_cache_dtype])
        raw_ssm_dtype = args.get("mamba_ssm_dtype")
        ssm_override = (
            raw_ssm_dtype.strip()
            if isinstance(raw_ssm_dtype, str)
            else (
                ""
                if raw_ssm_dtype is None or isinstance(raw_ssm_dtype, bool)
                else str(raw_ssm_dtype).strip()
            )
        )
        ssm_dtype = ssm_override or model.quantization.ssm_cache_dtype
        if ssm_dtype:
            cmd.extend(["--mamba-ssm-dtype", str(ssm_dtype)])
        if not model.enable_prefix_caching:
            cmd.append("--disable-radix-cache")
        if not model.enable_cuda_graph:
            cmd.append("--disable-cuda-graph")
        if model.speculative.enabled and model.speculative.method:
            method = model.speculative.method.strip().lower()
            if method in ("dflash", "dflash2"):
                cmd.extend(["--speculative-algorithm", "DFLASH"])
                if model.speculative.draft_model:
                    cmd.extend(
                        [
                            "--speculative-draft-model-path",
                            model.speculative.draft_model,
                        ]
                    )
                if model.speculative.num_speculative_tokens:
                    cmd.extend(
                        [
                            "--speculative-dflash-block-size",
                            str(model.speculative.num_speculative_tokens),
                        ]
                    )
            else:
                cmd.extend(["--speculative-algorithm", method.upper()])
                if model.speculative.draft_model:
                    cmd.extend(
                        [
                            "--speculative-draft-model-path",
                            model.speculative.draft_model,
                        ]
                    )
                if model.speculative.num_speculative_tokens:
                    cmd.extend(
                        [
                            "--speculative-num-steps",
                            str(model.speculative.num_speculative_tokens),
                        ]
                    )
        for flag_key in (
            "trust_remote_code",
            "enable_cache_report",
            "enable_nccl_nvls",
            "enable_fused_qk_norm_rope",
            "disable_prefill_cuda_graph",
        ):
            if args.get(flag_key):
                cmd.append(f"--{flag_key.replace('_', '-')}")
        for value_key in (
            "dist_init_addr",
            "nccl_port",
            "attention_backend",
            "mm_attention_backend",
            "cuda_graph_max_bs_decode",
            "chunked_prefill_size",
            "max_prefill_tokens",
            "mamba_radix_cache_strategy",
            "mamba_full_memory_ratio",
            "mamba_track_interval",
            "mm_processor_worker_num",
            "mm_io_worker_num",
            "schedule_conservativeness",
            "num_continuous_decode_steps",
            "decode_log_interval",
            "tool_call_parser",
            "reasoning_parser",
        ):
            val = args.get(value_key)
            if val is not None and not isinstance(val, bool) and val != "":
                cmd.extend([f"--{value_key.replace('_', '-')}", str(val)])

        return EngineLaunchSpec(
            engine=self.name,
            role=model.role,
            model_id=model.model_id,
            command=cmd,
            env=env,
            host=model.host,
            port=model.port,
            unix_socket=model.unix_socket,
            supports_kv_eviction=self.supports_kv_eviction,
            capabilities=list(model.capabilities),
            warnings=warnings,
            metadata={"runtime_installed": self.is_available()},
        )
