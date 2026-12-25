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

"""Unit tests for engine launch specs, v3 lento presets, and Four-Six/benchmark readers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.e2e.summarize_e2e import summarize_e2e_dir
from benchmarks.inference.summarize_results import collect_inference_summaries
from ruainfer.config import build_deployment_plan, load_config
from ruainfer.core.config import ModelConfig, QuantizationConfig, SpeculativeConfig
from ruainfer.core.errors import ConfigError
from ruainfer.core.roles import ModelRole
from ruainfer.engines import get_engine
from ruainfer.engines.kernels.sm103_blackwell import (
    build_modelopt_mixed_quant_config,
    build_qwen38_quant_layer_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
LENTO_DIR = REPO_ROOT / "configs" / "lento"
RUA_R1_DIR = REPO_ROOT / "configs" / "rua_r1"


def test_lento_yaml_presets_and_deployment_plans() -> None:
    """All official configs/lento/*.yaml presets parse and plan for A800/H100/B300/MI325X."""
    for name in (
        "a800_8gpu.yaml",
        "h100_8gpu.yaml",
        "b300_1gpu.yaml",
        "mi325x_3gpu.yaml",
    ):
        cfg_path = LENTO_DIR / name
        assert cfg_path.is_file()
        cfg = load_config(cfg_path)
        plan = build_deployment_plan(cfg, config_path=cfg_path)
        assert plan.stack_name == "lento"
        assert set(plan.endpoints) == {"qwen27b", "molmo", "fastseg"}
        assert set(plan.roles) == {"planner", "observer", "grounder", "segmenter"}
        assert "vllm.entrypoints.openai.api_server" in plan.endpoints["qwen27b"].argv
        assert "ruainfer.endpoint.role_worker" in plan.endpoints["molmo"].argv
        assert "ruainfer.endpoint.role_worker" in plan.endpoints["fastseg"].argv


def test_sglang_h100_dflash2_preset_and_launch_flags() -> None:
    """SGLang 0.5.22 DFlash2 H100 preset plans cleanly with verified CLI/env flags."""
    cfg_path = RUA_R1_DIR / "h100_8gpu_sglang_dflash2.yaml"
    assert cfg_path.is_file()
    cfg = load_config(cfg_path)
    plan = build_deployment_plan(cfg, config_path=cfg_path)
    assert plan.stack_name == "rua-r1-sglang-dflash2"
    assert set(plan.roles) == {"planner", "observer"}
    spec = plan.endpoints["qwen27b"]
    argv = spec.argv
    assert "sglang.launch_server" in argv
    assert spec.get_cli_option("--speculative-algorithm") == "DFLASH"
    assert (
        spec.get_cli_option("--speculative-draft-model-path")
        == "z-lab/Qwen3.8-27B-DFlash2"
    )
    assert spec.get_cli_option("--speculative-dflash-block-size") == "8"
    assert "--speculative-num-steps" not in argv
    assert spec.get_cli_option("--attention-backend") == "fa3"
    assert spec.get_cli_option("--mm-attention-backend") == "fa3"
    assert spec.get_cli_option("--mamba-ssm-dtype") == "bfloat16"
    assert spec.get_cli_option("--mamba-radix-cache-strategy") == "extra_buffer_lazy"
    assert "--enable-nccl-nvls" in argv
    assert "--enable-fused-qk-norm-rope" in argv
    assert "--shared-expert-tp1" not in argv
    assert spec.env["NCCL_NVLS_ENABLE"] == "1"
    assert spec.env["SGLANG_USE_1STAGE_ALLREDUCE"] == "1"

    # Also verify shared_expert_tp1 maps to env-only flag (not leaked to CLI).
    fp8_cfg = cfg.model_copy(deep=True)
    fp8_cfg.endpoints["qwen27b"].args["shared_expert_tp1"] = True
    fp8_plan = build_deployment_plan(fp8_cfg, config_path=cfg_path)
    fp8_spec = fp8_plan.endpoints["qwen27b"]
    assert fp8_spec.env["SGLANG_SHARED_EXPERT_TP1"] == "1"
    assert "--shared-expert-tp1" not in fp8_spec.argv

    # enable_nccl_nvls defaults NCCL_NVLS_ENABLE=1 when omitted from ep.env.
    nvls_cfg = cfg.model_copy(deep=True)
    nvls_cfg.endpoints["qwen27b"].env.pop("NCCL_NVLS_ENABLE", None)
    nvls_spec = build_deployment_plan(nvls_cfg, config_path=cfg_path).endpoints[
        "qwen27b"
    ]
    assert "--enable-nccl-nvls" in nvls_spec.argv
    assert nvls_spec.env["NCCL_NVLS_ENABLE"] == "1"

    # Explicit ep.env overrides both backend-injected env defaults.
    ovr_cfg = cfg.model_copy(deep=True)
    ovr_cfg.endpoints["qwen27b"].args["shared_expert_tp1"] = True
    ovr_cfg.endpoints["qwen27b"].env["NCCL_NVLS_ENABLE"] = "0"
    ovr_cfg.endpoints["qwen27b"].env["SGLANG_SHARED_EXPERT_TP1"] = "0"
    ovr_spec = build_deployment_plan(ovr_cfg, config_path=cfg_path).endpoints["qwen27b"]
    assert ovr_spec.env["NCCL_NVLS_ENABLE"] == "0"
    assert ovr_spec.env["SGLANG_SHARED_EXPERT_TP1"] == "0"

    # Falsy/bool mamba_ssm_dtype falls back to quantization.ssm_cache_dtype;
    # non-empty string overrides it.
    for falsy in (None, "", "   ", False, True):
        ssm_cfg = cfg.model_copy(deep=True)
        ssm_cfg.endpoints["qwen27b"].args["mamba_ssm_dtype"] = falsy
        ssm_spec = build_deployment_plan(ssm_cfg, config_path=cfg_path).endpoints[
            "qwen27b"
        ]
        assert ssm_spec.get_cli_option("--mamba-ssm-dtype") == "bfloat16"

    ssm_ovr_cfg = cfg.model_copy(deep=True)
    ssm_ovr_cfg.endpoints["qwen27b"].args["mamba_ssm_dtype"] = "float32"
    ssm_ovr_spec = build_deployment_plan(ssm_ovr_cfg, config_path=cfg_path).endpoints[
        "qwen27b"
    ]
    assert ssm_ovr_spec.get_cli_option("--mamba-ssm-dtype") == "float32"

    # List served_model_name emits first non-empty stripped entry (not JSON).
    served_cfg = cfg.model_copy(deep=True)
    served_cfg.endpoints["qwen27b"].args["served_model_name"] = [
        "Qwen3.8-27B-Base",
        "fallback",
    ]
    served_plan = build_deployment_plan(served_cfg, config_path=cfg_path)
    served_spec = served_plan.endpoints["qwen27b"]
    assert served_spec.get_cli_option("--served-model-name") == "Qwen3.8-27B-Base"
    assert served_plan.roles["planner"].model == "Qwen3.8-27B-Base"


def test_sglang_and_pytorch_backends() -> None:
    """SGLang and PyTorch backends build launch specs and enforce role constraints."""
    sglang = get_engine("sglang")
    planner = ModelConfig(
        role=ModelRole.PLANNER,
        model_id="Qwen/Qwen3.8-27B",
        engine="sglang",
        port=30000,
        tensor_parallel_size=4,
        quantization=QuantizationConfig(ssm_cache_dtype="bfloat16"),
        speculative=SpeculativeConfig(
            enabled=True, method=" mtp ", num_speculative_tokens=5
        ),
        engine_args={
            "tool_call_parser": "",
            "attention_backend": True,
            "schedule_conservativeness": 0.0,
            "mamba_ssm_dtype": False,
        },
    )
    sg_spec = sglang.build_launch_spec(planner)
    assert "sglang.launch_server" in sg_spec.command
    assert (
        sg_spec.command[sg_spec.command.index("--speculative-algorithm") + 1] == "MTP"
    )
    assert "--speculative-num-steps" in sg_spec.command
    assert "--tool-call-parser" not in sg_spec.command
    assert "--attention-backend" not in sg_spec.command
    assert (
        sg_spec.command[sg_spec.command.index("--schedule-conservativeness") + 1]
        == "0.0"
    )
    assert sg_spec.command[sg_spec.command.index("--mamba-ssm-dtype") + 1] == "bfloat16"

    dflash_planner = ModelConfig(
        role=ModelRole.PLANNER,
        model_id="Qwen/Qwen3.8-27B",
        engine="sglang",
        port=30122,
        tensor_parallel_size=8,
        quantization=QuantizationConfig(
            kv_cache_dtype="bfloat16", ssm_cache_dtype="bfloat16"
        ),
        speculative=SpeculativeConfig(
            enabled=True,
            method="dflash2",
            draft_model="z-lab/Qwen3.8-27B-DFlash2",
            num_speculative_tokens=8,
        ),
        engine_args={
            "served_model_name": ["Qwen3.8-27B-Base", "fallback"],
            "trust_remote_code": True,
            "attention_backend": "fa3",
            "mm_attention_backend": "fa3",
            "enable_nccl_nvls": True,
            "enable_fused_qk_norm_rope": True,
            "shared_expert_tp1": True,
            "mamba_radix_cache_strategy": "extra_buffer_lazy",
            "chunked_prefill_size": 32768,
            "disable_prefill_cuda_graph": True,
        },
        env={"SGLANG_SHARED_EXPERT_TP1": "0"},
    )
    df_spec = sglang.build_launch_spec(dflash_planner)
    cmd = df_spec.command
    assert cmd[cmd.index("--speculative-algorithm") + 1] == "DFLASH"
    assert cmd[cmd.index("--speculative-dflash-block-size") + 1] == "8"
    assert "--speculative-num-steps" not in cmd
    assert cmd[cmd.index("--served-model-name") + 1] == "Qwen3.8-27B-Base"
    assert cmd[cmd.index("--mamba-ssm-dtype") + 1] == "bfloat16"
    assert cmd[cmd.index("--attention-backend") + 1] == "fa3"
    assert cmd[cmd.index("--mamba-radix-cache-strategy") + 1] == "extra_buffer_lazy"
    assert "--enable-nccl-nvls" in cmd
    assert "--enable-fused-qk-norm-rope" in cmd
    assert "--disable-prefill-cuda-graph" in cmd
    assert "--trust-remote-code" in cmd
    assert df_spec.env["NCCL_NVLS_ENABLE"] == "1"
    # Explicit model.env takes precedence over backend default.
    assert df_spec.env["SGLANG_SHARED_EXPERT_TP1"] == "0"

    with pytest.raises(ConfigError, match="planner/observer"):
        sglang.validate_config(
            ModelConfig(
                role=ModelRole.GROUNDER, model_id="allenai/Molmo2-8B", engine="sglang"
            )
        )

    pytorch = get_engine("pytorch")
    am_actor = ModelConfig(
        role=ModelRole.AM_ACTOR,
        model_id="custom/am_actor",
        adapter="template",
        engine="pytorch",
        port=29999,
    )
    am_spec = pytorch.build_launch_spec(am_actor)
    assert "--serve-role" in am_spec.command
    assert "am_actor" in am_spec.command


def test_foursix_metadata_and_archived_result_summarizers() -> None:
    """Four-Six quantization layer specs and archived benchmark readers work on CPU."""
    spec, siblings = build_qwen38_quant_layer_spec(64)
    assert len(spec) == 401
    assert sum(1 for v in spec.values() if v == "NVFP4") == 193
    assert sum(1 for v in spec.values() if v == "FP8") == 208
    assert len(siblings) == 128

    cfg_q, hf_q = build_modelopt_mixed_quant_config(64)
    assert cfg_q["quant_algo"] == "MIXED_PRECISION"
    assert len(hf_q["quantization"]["quantized_layers"]) == 401

    inf_summary = collect_inference_summaries(REPO_ROOT / "benchmarks" / "results")
    assert set(inf_summary.keys()) == {"a800", "h100", "b300"}
    assert len(inf_summary["a800"]) > 0
    assert len(inf_summary["h100"]) > 0

    e2e_summary = summarize_e2e_dir(REPO_ROOT / "benchmarks" / "results" / "e2e")
    assert len(e2e_summary) >= 1
    assert e2e_summary[0]["total"] == 120


def test_minimal_harness_sim_only() -> None:
    """Minimal v3 Robot-Use-Agent harness simulation passes cleanly on CPU."""
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "examples" / "minimal_harness.py"),
            "--sim-only",
        ],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    sim_out = json.loads(proc.stdout)
    assert sim_out["mode"] == "sim-only"
    assert sim_out["success"] is True
    assert sim_out["turns"] == 4
    assert [step["tool"] for step in sim_out["trace"]] == [
        "locate_object",
        "grasp",
        "locate_object",
        "place",
    ]
