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

"""Plugin registry for ``RUAStack`` implementations."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module

from ruainfer.core.config import StackConfig
from ruainfer.core.errors import ConfigError
from ruainfer.stacks.base import RUAStack

_STACK_REGISTRY: dict[str, type[RUAStack]] = {}

_BUILTIN_STACKS: dict[str, tuple[str, str]] = {
    "lento": ("ruainfer.stacks.lento", "LentoStack"),
    "_template": ("ruainfer.stacks._template", "TemplateStack"),
}


def register_stack(name: str) -> Callable[[type[RUAStack]], type[RUAStack]]:
    """Register a ``RUAStack`` subclass under ``name``."""
    key = name.strip().lower()
    if not key:
        raise ValueError("stack name must be non-empty")

    def _decorator(cls: type[RUAStack]) -> type[RUAStack]:
        if not issubclass(cls, RUAStack):
            raise TypeError(f"{cls!r} must subclass RUAStack")
        _STACK_REGISTRY[key] = cls
        return cls

    return _decorator


def _ensure_builtin(name: str) -> None:
    if name in _STACK_REGISTRY:
        return
    target = _BUILTIN_STACKS.get(name)
    if target is None:
        return
    module_name, attr_name = target
    module = import_module(module_name)
    cls = getattr(module, attr_name)
    if name not in _STACK_REGISTRY:
        _STACK_REGISTRY[name] = cls


def get_stack(name: str) -> type[RUAStack]:
    """Return the registered ``RUAStack`` class for ``name``."""
    key = name.strip().lower()
    _ensure_builtin(key)
    cls = _STACK_REGISTRY.get(key)
    if cls is None:
        available = ", ".join(list_stacks())
        raise ConfigError(f"unknown RUAStack {name!r} (available: {available})")
    return cls


def list_stacks() -> list[str]:
    """Return all registered and built-in stack names."""
    return sorted(set(_STACK_REGISTRY) | set(_BUILTIN_STACKS))


def create_stack(config: StackConfig, *, name: str | None = None) -> RUAStack:
    """Instantiate the ``RUAStack`` matching ``name`` or ``config.name``."""
    target = (name or config.name or "lento").strip().lower()
    if target not in _STACK_REGISTRY and target not in _BUILTIN_STACKS:
        # Unknown user-defined stack names fall back to the generic RUAStack base.
        return RUAStack(config)
    stack_cls = get_stack(target)
    return stack_cls(config)
