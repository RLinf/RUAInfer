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

"""Unit tests for YAML configs and A800/H100/B300 engine launch command builders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.e2e.summarize_e2e import summarize_e2e_dir
from benchmarks.inference.summarize_results import collect_inference_summaries
from ruainfer.core.config import (
    HardwareConfig,
    ModelConfig,
    QuantizationConfig,
    RUAInferConfig,
    SpeculativeConfig,
    load_yaml,
)
from ruainfer.core.errors import ConfigError
from ruainfer.core.roles import ModelRole
from ruainfer.engines import get_engine
from ruainfer.engines.kernels.sm103_blackwell import (
    build_modelopt_mixed_quant_config,
    build_qwen38_quant_layer_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = REPO_ROOT / "configs"


def test_all_yaml_configs_load_and_validate() -> None:
    """Every hardware, model, and stack YAML under configs/ parses cleanly."""
    hw_files = sorted((CONFIGS_DIR / "hardware").glob("*.yaml"))
    assert {p.name for p in hw_files} == {
        "a800.yaml",
        "b300.yaml",
        "domestic.yaml",
        "h100.yaml",
        "mi325x.yaml",
        "rtx4090.yaml",
    }
    for hw_path in hw_files:
        hw = HardwareConfig.from_dict(load_yaml(hw_path))
        if hw_path.name == "b300.yaml":
            assert hw.max_gpus == 1
            assert hw.mps.enabled is True
        elif hw_path.name in ("rtx4090.yaml", "domestic.yaml"):
            assert hw.extra.get("status") == "TBD"

    model_files = sorted((CONFIGS_DIR / "models").rglob("*.yaml"))
    assert len(model_files) == 5
    for m_path in model_files:
        mc = ModelConfig.from_dict(load_yaml(m_path))
        assert mc.model_id

    stack_files = sorted((CONFIGS_DIR / "stacks").rglob("*.yaml"))
    assert len(stack_files) == 5
    for s_path in stack_files:
        sc = RUAInferConfig.from_yaml(s_path).stack
        assert sc.models


def test_a800_launch_specs_and_guards() -> None:
    """A800 stack emits DFlash2 TP=8 planner, isolated grounder, and blocks FP8."""
    sc = RUAInferConfig.from_yaml(
        CONFIGS_DIR / "stacks" / "lento" / "a800_8gpu.yaml"
    ).stack
    vllm = get_engine("vllm")

    planner_spec = vllm.build_launch_spec(sc.models["planner"], sc.hardware)
    assert "--tensor-parallel-size" in planner_spec.command
    tp_idx = planner_spec.command.index("--tensor-parallel-size")
    assert planner_spec.command[tp_idx + 1] == "8"
    assert planner_spec.env["VLLM_USE_V2_MODEL_RUNNER"] == "1"
    assert planner_spec.metadata["use_megakernel"] is False
    assert planner_spec.metadata["use_hopper_ext"] is False
    spec_idx = planner_spec.command.index("--speculative-config")
    assert json.loads(planner_spec.command[spec_idx + 1])["method"] == "dflash"

    grounder_spec = vllm.build_launch_spec(sc.models["grounder"], sc.hardware)
    assert grounder_spec.env["VLLM_USE_V2_MODEL_RUNNER"] == "0"
    assert grounder_spec.env["CUDA_VISIBLE_DEVICES"] == "6"

    seg_spec = vllm.build_launch_spec(sc.models["segmenter"], sc.hardware)
    assert "--role-config" in seg_spec.command
    assert seg_spec.metadata["runner"] == "pooling"
    assert seg_spec.env["CUDA_VISIBLE_DEVICES"] == "7"

    bad_fp8 = ModelConfig(
        role=ModelRole.PLANNER,
        model_id="Qwen/Qwen3.8-27B",
        quantization=QuantizationConfig(method="fp8"),
    )
    with pytest.raises(ConfigError, match="SM80"):
        vllm.validate_config(bad_fp8, sc.hardware)


def test_h100_launch_specs_enable_hopper_ext() -> None:
    """H100 stack enables SM90a HopperWorkerExtension and MTP5 flags."""
    sc = RUAInferConfig.from_yaml(
        CONFIGS_DIR / "stacks" / "lento" / "h100_8gpu.yaml"
    ).stack
    vllm = get_engine("vllm")

    planner_spec = vllm.build_launch_spec(sc.models["planner"], sc.hardware)
    assert planner_spec.metadata["use_hopper_ext"] is True
    assert planner_spec.env["VLLM_H100_FUSED_GDN_MTP"] == "1"
    assert planner_spec.env["VLLM_H100_GDN_SPLITV"] == "1"
    ext_idx = planner_spec.command.index("--worker-extension-cls")
    assert "sm90_hopper" in planner_spec.command[ext_idx + 1]


def test_b300_single_gpu_mps_and_megakernel() -> None:
    """B300 stack enforces single-GPU, enables MPS, and activates SM103a megakernel."""
    sc = RUAInferConfig.from_yaml(
        CONFIGS_DIR / "stacks" / "lento" / "b300_1gpu.yaml"
    ).stack
    vllm = get_engine("vllm")

    planner_spec = vllm.build_launch_spec(sc.models["planner"], sc.hardware)
    assert planner_spec.metadata["use_megakernel"] is True
    assert "RUAINFER_BLACKWELL_KERNELS" in planner_spec.env
    assert planner_spec.env["CUDA_MPS_PIPE_DIRECTORY"] == "/tmp/nvidia-mps"
    assert planner_spec.env["CUDA_VISIBLE_DEVICES"] == "0"

    grounder_spec = vllm.build_launch_spec(sc.models["grounder"], sc.hardware)
    assert grounder_spec.env["VLLM_USE_V2_MODEL_RUNNER"] == "0"
    assert grounder_spec.env["CUDA_MPS_PIPE_DIRECTORY"] == "/tmp/nvidia-mps"

    bad_multi_gpu = ModelConfig(
        role=ModelRole.PLANNER,
        model_id="Qwen/Qwen3.8-27B",
        gpus=[0, 1],
        tensor_parallel_size=2,
    )
    with pytest.raises(ConfigError, match="single-GPU"):
        vllm.validate_config(bad_multi_gpu, sc.hardware)


def test_sglang_and_pytorch_backends() -> None:
    """SGLang and PyTorch backends build launch specs and enforce role constraints."""
    sglang = get_engine("sglang")
    planner = ModelConfig(
        role=ModelRole.PLANNER,
        model_id="Qwen/Qwen3.8-27B",
        engine="sglang",
        port=30000,
        tensor_parallel_size=4,
        speculative=SpeculativeConfig(
            enabled=True, method="mtp", num_speculative_tokens=5
        ),
    )
    sg_spec = sglang.build_launch_spec(planner)
    assert "sglang.launch_server" in sg_spec.command
    assert "--speculative-algorithm" in sg_spec.command

    with pytest.raises(ConfigError, match="planner/observer"):
        sglang.validate_config(
            ModelConfig(
                role=ModelRole.GROUNDER, model_id="allenai/Molmo2-8B", engine="sglang"
            )
        )

    pytorch = get_engine("pytorch")
    sc_tpl = RUAInferConfig.from_yaml(
        CONFIGS_DIR / "stacks" / "_template" / "stack.yaml"
    ).stack
    am_spec = pytorch.build_launch_spec(sc_tpl.models["am_actor"], sc_tpl.hardware)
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


def test_lento_role_rpc_commands_parse_in_launcher() -> None:
    """Role-RPC commands emitted from stack configs stay minimal and config-driven."""
    import subprocess
    import sys

    from ruainfer.orchestrator.launcher import (
        StackLauncher,
        _build_parser,
        _resolve_single_role_config,
    )

    parser = _build_parser()
    for cfg_name in ("a800_8gpu.yaml", "h100_8gpu.yaml", "b300_1gpu.yaml"):
        cfg_path = CONFIGS_DIR / "stacks" / "lento" / cfg_name
        sc = RUAInferConfig.from_yaml(cfg_path).stack
        assert sc.source_path == str(cfg_path.resolve())
        plan = StackLauncher(sc).build_plan()
        for proc in plan["processes"]:
            if proc["role"] not in ("grounder", "segmenter"):
                continue
            cmd = proc["command"]
            assert cmd[:3] == [cmd[0], "-m", "ruainfer.orchestrator.launcher"]
            assert "--config" in cmd
            assert "--role-config" not in cmd
            parsed = parser.parse_args(cmd[3:])
            resolved = _resolve_single_role_config(parsed)
            assert resolved.role.value == proc["role"]
            assert resolved.port == proc["port"]
            if proc["role"] == "segmenter":
                assert resolved.engine_args["runner"] == "pooling"
                assert "detector_checkpoint" in resolved.engine_args
                assert "matcher_checkpoint" in resolved.engine_args

    # Also verify inline --role-config works without a backing stack YAML
    vllm = get_engine("vllm")
    inline_cfg = ModelConfig(
        role=ModelRole.SEGMENTER,
        model_id="FastSAM-x+SigLIP2",
        port=29324,
        engine_args={
            "runner": "pooling",
            "detector_checkpoint": "/weights/FastSAM-x.pt",
            "matcher_checkpoint": "/weights/siglip2",
        },
    )
    inline_spec = vllm.build_launch_spec(inline_cfg)
    inline_parsed = parser.parse_args(inline_spec.command[3:])
    inline_resolved = _resolve_single_role_config(inline_parsed)
    assert inline_resolved.engine_args["detector_checkpoint"] == "/weights/FastSAM-x.pt"

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "examples" / "minimal_rua_agent.py"),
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
