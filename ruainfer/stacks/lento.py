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

"""Built-in ``LentoStack`` coordinating planner, observer, grounder, and segmenter."""

from __future__ import annotations

from pathlib import Path

from ruainfer.core.config import (
    HardwareConfig,
    ModelConfig,
    MpsConfig,
    QuantizationConfig,
    SpeculativeConfig,
    StackConfig,
    load_stack_config,
)
from ruainfer.core.roles import ModelRole
from ruainfer.stacks.base import RUAStack
from ruainfer.stacks.registry import register_stack


def _repo_configs_root() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "stacks" / "lento"


@register_stack("lento")
class LentoStack(RUAStack):
    """Turnkey RUAStack for the 4-role Lento embodied inference architecture."""

    stack_name = "lento"
    required_roles = frozenset(
        {
            ModelRole.PLANNER,
            ModelRole.OBSERVER,
            ModelRole.GROUNDER,
            ModelRole.SEGMENTER,
        }
    )
    optional_roles = frozenset({ModelRole.AM_ACTOR, ModelRole.CUSTOM})

    @classmethod
    def default_config(
        cls,
        hardware: str = "b300",
        *,
        configs_dir: Path | None = None,
    ) -> StackConfig:
        """Load the canonical ``LentoStack`` YAML config or synthesize defaults."""
        hw_key = hardware.strip().lower()
        search_dir = configs_dir or _repo_configs_root()
        if search_dir.is_dir():
            matches = sorted(search_dir.glob(f"{hw_key}*.yaml"))
            if matches:
                return load_stack_config(matches[0])

        is_single_gpu = hw_key in {"b300", "rtx4090"}
        gpus = [0] if is_single_gpu else list(range(8))
        tp = 1 if is_single_gpu else 8
        hw_cfg = HardwareConfig(
            profile=hw_key,
            gpu_ids=gpus,
            max_gpus=1 if hw_key == "b300" else len(gpus),
            precision="nvfp4" if hw_key == "b300" else "bf16",
            mps=MpsConfig(
                enabled=hw_key == "b300",
                active_thread_percentage=100 if hw_key == "b300" else None,
            ),
        )
        models = {
            ModelRole.PLANNER.value: ModelConfig(
                role=ModelRole.PLANNER,
                model_id="Qwen/Qwen3.8-27B",
                adapter="qwen_vlm",
                engine="vllm",
                port=33710 if is_single_gpu else 26793,
                gpus=list(gpus),
                tensor_parallel_size=tp,
                gpu_memory_utilization=0.45 if is_single_gpu else 0.50,
                max_model_len=65536,
                max_num_seqs=1 if is_single_gpu else 4,
                speculative=SpeculativeConfig(
                    enabled=True,
                    method="dflash2" if hw_key != "h100" else "mtp",
                    num_speculative_tokens=7 if hw_key != "h100" else 5,
                ),
                quantization=QuantizationConfig(
                    method="modelopt_mix" if hw_key == "b300" else None,
                    kv_cache_dtype="fp8" if hw_key == "b300" else "bfloat16",
                ),
                capabilities=[
                    "chat_completions",
                    "tool_calling",
                    "vision",
                    "kv_eviction",
                ],
            ),
            ModelRole.OBSERVER.value: ModelConfig(
                role=ModelRole.OBSERVER,
                model_id="Qwen/Qwen3.8-27B",
                adapter="qwen_vlm",
                engine="vllm",
                port=33710 if is_single_gpu else 26793,
                gpus=list(gpus),
                tensor_parallel_size=tp,
                gpu_memory_utilization=0.45 if is_single_gpu else 0.50,
                capabilities=["chat_completions", "vision", "kv_eviction"],
                engine_args={"shared_endpoint_with": "planner"},
            ),
            ModelRole.GROUNDER.value: ModelConfig(
                role=ModelRole.GROUNDER,
                model_id="allenai/Molmo2-8B",
                adapter="molmo",
                engine="vllm",
                port=28320,
                gpus=[0] if is_single_gpu else [6],
                tensor_parallel_size=1,
                gpu_memory_utilization=0.18 if is_single_gpu else 0.28,
                max_model_len=4096,
                max_num_seqs=8,
                speculative=SpeculativeConfig(
                    enabled=True, method="point_ngram", num_speculative_tokens=7
                ),
                capabilities=["ground", "ground_surface", "verify", "point_xy"],
            ),
            ModelRole.SEGMENTER.value: ModelConfig(
                role=ModelRole.SEGMENTER,
                model_id="FastSAM-x+SigLIP2",
                adapter="fast_perception",
                engine="vllm",
                port=29324,
                gpus=[0] if is_single_gpu else [7],
                tensor_parallel_size=1,
                gpu_memory_utilization=0.06 if is_single_gpu else 0.08,
                max_model_len=64,
                max_num_seqs=64,
                enable_prefix_caching=False,
                capabilities=["perceive", "segment", "category_batch"],
            ),
        }
        return StackConfig(name="lento", hardware=hw_cfg, models=models)
