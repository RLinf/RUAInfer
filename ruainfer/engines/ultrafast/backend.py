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

"""Fixed Lento TP8 engine. One worker owns three protocol listeners."""

from __future__ import annotations

import os
from pathlib import Path

from ruainfer.config.plan_models import RoleManifestBinding
from ruainfer.config.schema import EndpointConfig
from ruainfer.core.config import HardwareConfig, ModelConfig, SpeculativeConfig
from ruainfer.core.errors import ConfigError
from ruainfer.core.roles import ModelRole
from ruainfer.engines.base import EngineBackend, EngineLaunchSpec
from ruainfer.engines.registry import get_engine, register_engine

WORKER = Path(__file__).with_name("worker.py")
RPC = {
    "grounder": ("Molmo2-8B", ["ground", "ground_surface", "point_xy"]),
    "segmenter": (
        "FastSAM-x+SigLIP2",
        ["perceive", "segment", "category_batch", "mask_rle"],
    ),
}
CHAT = ["chat_completions", "tool_calling", "vision"]


def _prepared(root: str | None) -> bool:
    return bool(root) and all(
        (Path(root) / name).is_file()
        for name in ("scripts/env.sh", ".vla/config.sh", ".vla/current/x07.json")
    )


@register_engine("ultrafast")
class UltrafastEngineBackend(EngineBackend):
    """Optional fixed-workload backend for Lento on eight A800 GPUs."""

    name = "ultrafast"
    supports_speculative_decoding = True

    @classmethod
    def is_available(cls) -> bool:
        """Check the external environment without importing GPU libraries."""
        return _prepared(os.getenv("ULTRAFAST_LENTO_ROOT"))

    def build_launch_spec(
        self,
        model: ModelConfig,
        hardware: HardwareConfig | None = None,
        *,
        python_executable: str | None = None,
        config_path: str | Path | None = None,
    ) -> EngineLaunchSpec:
        """Translate the fixed model contract into a worker command."""
        # OptimizedRuntime in the pinned checkout sets this exact allocator limit.
        if model.gpu_memory_utilization != 0.85:
            raise ConfigError("ultrafast requires gpu_memory_utilization=0.85")
        spec = model.speculative
        if not (
            model.role == ModelRole.PLANNER
            and not model.unix_socket
            and not model.quantization.method
            and not model.max_num_batched_tokens
            and not spec.draft_model
            and not spec.extra
            and model.model_id == "Qwen-Lento-1.0"
            and model.host == "127.0.0.1"
            and model.tensor_parallel_size
            == len(set(model.gpus))
            == len(model.gpus)
            == 8
            and model.data_parallel_size == 1
            and model.dtype == "bfloat16"
            and model.enable_cuda_graph
            and model.enable_prefix_caching
            and model.max_model_len == 65280
            and spec.enabled
            and spec.method == "dflash2"
            and spec.num_speculative_tokens == 7
        ):
            raise ConfigError(
                "ultrafast requires local Lento BF16 TP8, context 65280, graphs, prefix cache and DFlash2 K=7"
            )
        ports = [model.port, *(model.engine_args.get(f"{role}_port") for role in RPC)]
        if (
            set(model.engine_args) != {"grounder_port", "segmenter_port"}
            or any(type(p) is not int or not 1 <= p <= 65535 for p in ports)
            or len(set(ports)) != 3
        ):
            raise ConfigError("ultrafast requires three distinct TCP ports")
        cmd = [
            "bash",
            str(WORKER.with_name("launch.sh")),
            "--port",
            str(model.port),
            "--grounder-port",
            str(ports[1]),
            "--segmenter-port",
            str(ports[2]),
        ]
        return EngineLaunchSpec(
            engine=self.name,
            role=model.role,
            model_id=model.model_id,
            host=model.host,
            port=model.port,
            command=cmd,
            env={**model.env, "CUDA_VISIBLE_DEVICES": ",".join(map(str, model.gpus))},
            capabilities=list(CHAT),
        )


def build_endpoint_launch(
    ep: EndpointConfig, port: int, *, preflight: bool
) -> EngineLaunchSpec:
    """Adapt the v3 endpoint to the registered engine interface."""
    s = ep.speculative
    if (
        ep.args
        or ep.python
        or ep.unix_socket
        or ep.enforce_eager
        or ep.quantization
        or ep.plugins
        or ep.max_num_batched_tokens
        or ep.max_num_seqs
        or ep.mps
        or "CUDA_VISIBLE_DEVICES" in ep.env
        or ep.capabilities
        or s is None
        or s.model_fields_set - {"enabled", "method", "num_tokens"}
    ):
        raise ConfigError("unsupported ultrafast option for the fixed A800 preset")
    model = ModelConfig(
        role=ModelRole.PLANNER,
        model_id=ep.model,
        engine="ultrafast",
        host=ep.host,
        port=port,
        gpus=ep.gpus,
        tensor_parallel_size=ep.tp,
        data_parallel_size=ep.dp,
        dtype=ep.dtype,
        gpu_memory_utilization=ep.gpu_memory_utilization,
        max_model_len=ep.max_model_len,
        enable_prefix_caching=ep.enable_prefix_caching,
        enable_cuda_graph=ep.enable_cuda_graph,
        speculative=SpeculativeConfig(
            enabled=s.enabled, method=s.method, num_speculative_tokens=s.num_tokens
        ),
        engine_args=ep.options,
        env=ep.env,
    )
    launch = get_engine("ultrafast").build_launch_spec(model)
    if preflight and not _prepared(
        ep.env.get("ULTRAFAST_LENTO_ROOT", os.getenv("ULTRAFAST_LENTO_ROOT"))
    ):
        raise ConfigError(
            "Set ULTRAFAST_LENTO_ROOT to the RUA/Lento-1.0 directory prepared with scripts/run.sh --check"
        )
    return launch


def bind_role(binding: RoleManifestBinding, ep: EndpointConfig) -> RoleManifestBinding:
    """Resolve per-role wire protocol while retaining one supervisor identity."""
    role = binding.role
    if role in ("planner", "observer"):
        caps = CHAT
    elif role in RPC:
        binding.api = role
        binding.adapter = "ultrafast"
        binding.model, caps = RPC[role]
        binding.base_url = f"http://{ep.host}:{ep.options[role + '_port']}"
        binding.healthcheck_url = binding.base_url + "/health"
    else:
        raise ConfigError(f"unsupported ultrafast role {role!r}")
    if set(binding.capabilities) - set(caps):
        raise ConfigError(f"unsupported ultrafast capabilities for {role}")
    binding.capabilities = binding.capabilities or list(caps)
    return binding
