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

"""RUAInfer standalone embodied inference serving engine and client SDK."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ruainfer.client.discovery import RUAInferClient as RUAInferClient
    from ruainfer.core.config import (
        HardwareConfig as HardwareConfig,
    )
    from ruainfer.core.config import (
        ModelConfig as ModelConfig,
    )
    from ruainfer.core.config import (
        RUAInferConfig as RUAInferConfig,
    )
    from ruainfer.core.config import (
        StackConfig as StackConfig,
    )
    from ruainfer.core.manifest import (
        RoleEndpoint as RoleEndpoint,
    )
    from ruainfer.core.manifest import (
        StackManifest as StackManifest,
    )
    from ruainfer.core.roles import ModelRole as ModelRole

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "HardwareConfig": ("ruainfer.core.config", "HardwareConfig"),
    "ModelConfig": ("ruainfer.core.config", "ModelConfig"),
    "IngressMediaPipeline": ("ruainfer.media.pipeline", "IngressMediaPipeline"),
    "ModelRole": ("ruainfer.core.roles", "ModelRole"),
    "ObservationStore": ("ruainfer.session.observation_store", "ObservationStore"),
    "SessionControlManager": ("ruainfer.session.control", "SessionControlManager"),
    "RUAInferClient": ("ruainfer.client.discovery", "RUAInferClient"),
    "RUAInferConfig": ("ruainfer.core.config", "RUAInferConfig"),
    "RoleEndpoint": ("ruainfer.core.manifest", "RoleEndpoint"),
    "StackConfig": ("ruainfer.core.config", "StackConfig"),
    "StackManifest": ("ruainfer.core.manifest", "StackManifest"),
}

__all__ = ["__version__", *sorted(_LAZY_EXPORTS)]


def __getattr__(name: str) -> Any:
    """Resolve top-level exports lazily to keep startup lightweight."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    from importlib import import_module

    module = import_module(module_name)
    return getattr(module, attr_name)
