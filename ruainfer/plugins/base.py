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

"""Base interfaces, runtime probe, and errors for opt-in RUAInfer plugins."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from ruainfer.config.plan_models import EndpointLaunchSpec
from ruainfer.config.schema import EndpointConfig, PluginConfig
from ruainfer.core.errors import RUAInferError


class PluginError(RUAInferError):
    """Base exception for opt-in plugin failures."""


class PluginNotFoundError(PluginError, KeyError):
    """Raised when a configured plugin name is not registered."""


class PluginPreflightError(PluginError):
    """Raised when a plugin's config or runtime prerequisites are not satisfied."""


@dataclass
class RuntimeProbe:
    """Lazy environment probe for plugin preflight checks.

    Tests may pass explicit ``available_modules`` and ``gpu_capabilities`` to
    exercise preflight pass/failure behavior deterministically without GPUs.
    """

    available_modules: frozenset[str] | set[str] | None = None
    gpu_capabilities: list[tuple[int, int]] | None = None

    def is_module_available(self, module_name: str) -> bool:
        """Return whether ``module_name`` can be resolved in the active runtime."""
        if self.available_modules is not None:
            return module_name in self.available_modules
        try:
            return importlib.util.find_spec(module_name) is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            return False

    def get_gpu_capabilities(
        self, gpu_ids: list[int] | None = None
    ) -> list[tuple[int, int]]:
        """Return CUDA ``(major, minor)`` compute capabilities for target GPUs."""
        all_caps = (
            list(self.gpu_capabilities)
            if self.gpu_capabilities is not None
            else self._detect_system_gpu_capabilities()
        )
        if not gpu_ids:
            return all_caps
        selected: list[tuple[int, int]] = []
        for idx in gpu_ids:
            if 0 <= idx < len(all_caps):
                selected.append(all_caps[idx])
        return selected

    @staticmethod
    def _detect_system_gpu_capabilities() -> list[tuple[int, int]]:
        """Detect CUDA compute capabilities lazily via torch or nvidia-smi."""
        if importlib.util.find_spec("torch") is not None:
            try:
                import torch

                if torch.cuda.is_available():
                    return [
                        tuple(int(x) for x in torch.cuda.get_device_capability(i))  # type: ignore[misc]
                        for i in range(torch.cuda.device_count())
                    ]
            except Exception:
                pass

        smi = shutil.which("nvidia-smi")
        if not smi:
            return []
        try:
            proc = subprocess.run(
                [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
                check=True,
                capture_output=True,
                text=True,
                timeout=2.0,
            )
        except Exception:
            return []

        caps: list[tuple[int, int]] = []
        for line in proc.stdout.splitlines():
            stripped = line.strip()
            if not stripped or "." not in stripped:
                continue
            major_s, minor_s = stripped.split(".", 1)
            try:
                caps.append((int(major_s), int(minor_s)))
            except ValueError:
                continue
        return caps


class EndpointPlugin(ABC):
    """Abstract interface for opt-in endpoint optimization plugins."""

    name: ClassVar[str] = "base"
    description: ClassVar[str] = ""

    def supports_endpoint(self, endpoint: EndpointConfig) -> bool:
        """Return whether this plugin applies to ``endpoint``."""
        del endpoint
        return True

    @abstractmethod
    def preflight_check(
        self,
        endpoint: EndpointConfig,
        plugin_config: PluginConfig | None = None,
        *,
        probe: RuntimeProbe | None = None,
    ) -> None:
        """Verify config and runtime prerequisites, raising ``PluginPreflightError``."""

    @abstractmethod
    def apply(
        self,
        endpoint_spec: EndpointLaunchSpec,
        endpoint: EndpointConfig,
        plugin_config: PluginConfig | None = None,
    ) -> EndpointLaunchSpec:
        """Mutate ``endpoint_spec`` with plugin CLI flags, env vars, and hooks."""
