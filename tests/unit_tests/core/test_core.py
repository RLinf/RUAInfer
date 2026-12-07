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

"""Unit tests for ``ruainfer.core`` and lazy top-level exports."""

from __future__ import annotations

from pathlib import Path

import pytest

import ruainfer
from ruainfer.core import (
    BUILTIN_ROLES,
    MANIFEST_PATH,
    PROTOCOL_VERSION,
    RESERVED_ROLES,
    ConfigError,
    ManifestError,
    ModelConfig,
    ModelRole,
    RoleEndpoint,
    RoleNotFoundError,
    RoleProtocol,
    RUAInferConfig,
    StackConfig,
    StackManifest,
    default_protocol_for_role,
    load_stack_config,
    parse_role,
)


def test_lazy_top_level_exports() -> None:
    assert ruainfer.__version__ == "0.1.0"
    assert ruainfer.ModelRole is ModelRole
    assert ruainfer.StackManifest is StackManifest
    with pytest.raises(AttributeError):
        _ = ruainfer.does_not_exist  # type: ignore[attr-defined]


def test_model_role_exact_six_members() -> None:
    expected = {"planner", "observer", "grounder", "segmenter", "am_actor", "custom"}
    assert {role.value for role in ModelRole} == expected
    assert len(ModelRole) == 6
    assert {r.value for r in BUILTIN_ROLES} == {
        "planner",
        "observer",
        "grounder",
        "segmenter",
    }
    assert {r.value for r in RESERVED_ROLES} == {"am_actor", "custom"}
    assert parse_role("PLANNER") is ModelRole.PLANNER
    assert default_protocol_for_role(ModelRole.PLANNER) is RoleProtocol.OPENAI_HTTP
    assert default_protocol_for_role(ModelRole.OBSERVER) is RoleProtocol.OPENAI_HTTP
    assert default_protocol_for_role(ModelRole.GROUNDER) is RoleProtocol.ROLE_RPC
    assert default_protocol_for_role(ModelRole.SEGMENTER) is RoleProtocol.ROLE_RPC
    assert default_protocol_for_role(ModelRole.AM_ACTOR) is RoleProtocol.ROLE_RPC
    assert default_protocol_for_role(ModelRole.CUSTOM) is RoleProtocol.ROLE_RPC


def test_stack_manifest_roundtrip() -> None:
    manifest = StackManifest(
        stack="lento",
        hardware="b300",
        roles={
            "planner": RoleEndpoint(
                url="http://127.0.0.1:8000/v1",
                protocol="openai_http",
                model_id="Qwen/Qwen3.8-27B",
                capabilities=("chat", "prefix_caching"),
            ),
            "grounder": RoleEndpoint(
                url="http://127.0.0.1:8002",
                protocol="role_rpc",
                model_id="allenai/Molmo2-8B",
                capabilities=("point", "verify"),
            ),
        },
        extra={"mps": True},
    )
    assert manifest.protocol_version == PROTOCOL_VERSION == "1.0"
    assert MANIFEST_PATH == "/v1/ruainfer/manifest"

    raw_json = manifest.to_json()
    restored = StackManifest.from_json(raw_json)
    assert restored == manifest
    assert restored.require_role(ModelRole.GROUNDER).model_id == "allenai/Molmo2-8B"
    with pytest.raises(RoleNotFoundError):
        restored.require_role(ModelRole.SEGMENTER)


def test_stack_manifest_validation_errors() -> None:
    with pytest.raises(ManifestError):
        RoleEndpoint(url="", protocol="role_rpc")
    with pytest.raises(ManifestError):
        RoleEndpoint(url="http://127.0.0.1:8000", protocol="grpc")
    with pytest.raises(ManifestError):
        StackManifest.from_dict(
            {
                "protocol_version": "1.0",
                "roles": {
                    "verifier": {
                        "url": "http://127.0.0.1:9000",
                        "protocol": "role_rpc",
                    }
                },
            }
        )


def test_stack_config_yaml_loading(tmp_path: Path) -> None:
    yaml_path = tmp_path / "stack.yaml"
    yaml_path.write_text(
        """
stack:
  name: lento
  gateway_host: 127.0.0.1
  gateway_port: 8090
  hardware:
    profile: b300
    max_gpus: 1
    precision: nvfp4
    mps:
      enabled: true
      active_thread_percentage: 60
  models:
    planner:
      model_id: Qwen/Qwen3.8-27B-NVFP4
      engine: vllm
      port: 8000
      gpus: [0]
      gpu_memory_utilization: 0.55
      speculative:
        method: dflash2
        num_speculative_tokens: 7
      quantization:
        method: nvfp4
        kv_cache_dtype: fp8
    grounder:
      model_id: allenai/Molmo2-8B-NVFP4
      port: 8002
      gpus: [0]
      mps_thread_percentage: 25
""",
        encoding="utf-8",
    )
    cfg = load_stack_config(yaml_path)
    assert isinstance(cfg, StackConfig)
    assert cfg.name == "lento"
    assert cfg.gateway_port == 8090
    assert cfg.hardware.profile == "b300"
    assert cfg.hardware.mps.enabled is True
    assert cfg.hardware.mps.active_thread_percentage == 60
    planner = cfg.models["planner"]
    assert isinstance(planner, ModelConfig)
    assert planner.speculative.method == "dflash2"
    assert planner.speculative.num_speculative_tokens == 7
    assert planner.quantization.method == "nvfp4"
    assert cfg.models["grounder"].mps_thread_percentage == 25

    top = RUAInferConfig.from_yaml(yaml_path)
    assert top.to_dict()["name"] == "lento"


def test_missing_yaml_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_stack_config(tmp_path / "nonexistent.yaml")
