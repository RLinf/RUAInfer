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

"""Pluggable embodied AI stack definitions (``RUAStack``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ruainfer.stacks._template import TemplateStack
    from ruainfer.stacks.base import RUAStack
    from ruainfer.stacks.lento import LentoStack
    from ruainfer.stacks.registry import (
        create_stack,
        get_stack,
        list_stacks,
        register_stack,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "LentoStack": ("ruainfer.stacks.lento", "LentoStack"),
    "RUAStack": ("ruainfer.stacks.base", "RUAStack"),
    "TemplateStack": ("ruainfer.stacks._template", "TemplateStack"),
    "create_stack": ("ruainfer.stacks.registry", "create_stack"),
    "get_stack": ("ruainfer.stacks.registry", "get_stack"),
    "list_stacks": ("ruainfer.stacks.registry", "list_stacks"),
    "register_stack": ("ruainfer.stacks.registry", "register_stack"),
}

__all__ = [
    "LentoStack",
    "RUAStack",
    "TemplateStack",
    "create_stack",
    "get_stack",
    "list_stacks",
    "register_stack",
]


def __getattr__(name: str) -> Any:
    """Resolve stack exports lazily."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    from importlib import import_module

    module = import_module(module_name)
    return getattr(module, attr_name)
