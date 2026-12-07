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

"""Pure-CPU unit tests for ``ruainfer.stacks``."""

from __future__ import annotations

from pathlib import Path

import pytest

from ruainfer.core.config import ModelConfig, StackConfig, load_stack_config
from ruainfer.core.errors import ConfigError, RoleNotFoundError
from ruainfer.core.roles import ModelRole, RoleProtocol
from ruainfer.stacks import (
    LentoStack,
    RUAStack,
    TemplateStack,
    create_stack,
    get_stack,
    list_stacks,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_stack_registry_and_lento_defaults() -> None:
    names = list_stacks()
    assert {"lento", "_template"}.issubset(names)
    assert get_stack("lento") is LentoStack
    assert get_stack("_template") is TemplateStack

    for hw in ("b300", "h100", "a800"):
        cfg = LentoStack.default_config(hw)
        stack = create_stack(cfg)
        assert isinstance(stack, LentoStack)
        warnings = stack.validate()
        assert warnings == []
        # observer shares endpoint with planner in the default configs
        assert set(stack.launch_roles()) == {"planner", "grounder", "segmenter"}
        manifest = stack.build_manifest()
        assert set(manifest.roles) == {"planner", "observer", "grounder", "segmenter"}
        assert manifest.roles["observer"].url == manifest.roles["planner"].url
        assert manifest.roles["planner"].protocol == RoleProtocol.OPENAI_HTTP.value
        assert manifest.roles["grounder"].protocol == RoleProtocol.ROLE_RPC.value
        assert manifest.roles["segmenter"].protocol == RoleProtocol.ROLE_RPC.value


def test_lento_stack_validation_errors_and_subset() -> None:
    incomplete = StackConfig(
        name="lento",
        models={
            "planner": ModelConfig(role=ModelRole.PLANNER, model_id="qwen"),
        },
    )
    stack = LentoStack(incomplete)
    with pytest.raises(ConfigError):
        stack.validate()

    cfg = LentoStack.default_config("b300")
    full_stack = LentoStack(cfg)
    with pytest.raises(RoleNotFoundError):
        full_stack.active_roles(["planner", "am_actor"])

    subset_manifest = full_stack.build_manifest(subset=["grounder", "segmenter"])
    assert set(subset_manifest.roles) == {"grounder", "segmenter"}


def test_template_stack_yaml_loads_and_validates() -> None:
    template_yaml = REPO_ROOT / "configs" / "stacks" / "_template" / "stack.yaml"
    cfg = load_stack_config(template_yaml)
    stack = create_stack(cfg)
    assert isinstance(stack, TemplateStack)
    assert stack.validate() == []
    manifest = stack.build_manifest()
    assert {"planner", "observer", "am_actor", "custom"}.issubset(manifest.roles)
    assert manifest.roles["am_actor"].protocol == RoleProtocol.ROLE_RPC.value
    assert manifest.roles["custom"].protocol == RoleProtocol.ROLE_RPC.value

    generic = create_stack(StackConfig(name="my_future_stack"))
    assert type(generic) is RUAStack
