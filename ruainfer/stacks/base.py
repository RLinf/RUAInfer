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

"""Base ``RUAStack`` abstraction mapping embodied pipelines to role endpoints."""

from __future__ import annotations

from abc import ABC
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

from ruainfer.core.config import ModelConfig, StackConfig
from ruainfer.core.errors import ConfigError, RoleNotFoundError
from ruainfer.core.manifest import PROTOCOL_VERSION, RoleEndpoint, StackManifest
from ruainfer.core.roles import ModelRole, default_protocol_for_role, parse_role


class RUAStack(ABC):
    """Abstract multi-role stack orchestrating model roles and manifest assembly."""

    stack_name: ClassVar[str] = "base"
    required_roles: ClassVar[frozenset[ModelRole]] = frozenset()
    optional_roles: ClassVar[frozenset[ModelRole]] = frozenset(
        {
            ModelRole.PLANNER,
            ModelRole.OBSERVER,
            ModelRole.GROUNDER,
            ModelRole.SEGMENTER,
            ModelRole.AM_ACTOR,
            ModelRole.CUSTOM,
        }
    )

    def __init__(self, config: StackConfig) -> None:
        self._config = config

    @property
    def config(self) -> StackConfig:
        """Return the ``StackConfig`` bound to this stack."""
        return self._config

    def active_roles(
        self, subset: Iterable[str] | None = None
    ) -> dict[str, ModelConfig]:
        """Return configured roles, optionally filtered to ``subset``."""
        models = self._config.models
        if subset is None:
            return dict(models)
        wanted = {parse_role(r).value for r in subset}
        missing = sorted(wanted - set(models))
        if missing:
            raise RoleNotFoundError(
                missing[0],
                f"requested role(s) {missing} are not configured in stack {self._config.name!r}",
            )
        return {k: v for k, v in models.items() if k in wanted}

    def launch_roles(
        self, subset: Iterable[str] | None = None
    ) -> dict[str, ModelConfig]:
        """Return roles that require launching their own engine/gateway process.

        Roles declaring ``engine_args["shared_endpoint_with"]`` reuse the target
        role's process when that target role is active in the same launch set.
        """
        active = self.active_roles(subset)
        out: dict[str, ModelConfig] = {}
        for role_name, model_cfg in active.items():
            shared = model_cfg.engine_args.get("shared_endpoint_with")
            if isinstance(shared, str) and shared in active and shared != role_name:
                continue
            out[role_name] = model_cfg
        return out

    def validate(self) -> list[str]:
        """Validate stack invariants and return non-fatal warnings."""
        warnings: list[str] = []
        configured = {parse_role(k) for k in self._config.models}
        missing = sorted(r.value for r in self.required_roles - configured)
        if missing:
            raise ConfigError(
                f"stack {self.stack_name!r} is missing required role(s): {missing}"
            )
        for role_name, model_cfg in self._config.models.items():
            shared = model_cfg.engine_args.get("shared_endpoint_with")
            if isinstance(shared, str) and shared not in self._config.models:
                raise ConfigError(
                    f"role {role_name!r} sets shared_endpoint_with={shared!r}, "
                    "which is not configured in stack.models"
                )
        if self._config.hardware.max_gpus == 1:
            total_mem = sum(
                float(cfg.gpu_memory_utilization)
                for cfg in self.launch_roles().values()
            )
            if total_mem > 1.0:
                warnings.append(
                    f"sum of co-located gpu_memory_utilization={total_mem:.2f} exceeds 1.0"
                )
        return warnings

    def build_manifest(
        self,
        *,
        role_urls: Mapping[str, str] | None = None,
        subset: Iterable[str] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> StackManifest:
        """Assemble a ``StackManifest`` from active roles and bound endpoint URLs."""
        active = self.active_roles(subset)
        urls = dict(role_urls or {})
        endpoints: dict[str, RoleEndpoint] = {}
        for role_name, model_cfg in active.items():
            shared = model_cfg.engine_args.get("shared_endpoint_with")
            if isinstance(shared, str) and shared in active:
                target_url = urls.get(shared) or active[shared].endpoint_url
            else:
                target_url = urls.get(role_name) or model_cfg.endpoint_url
            protocol = default_protocol_for_role(model_cfg.role).value
            role_extra: dict[str, Any] = {
                "engine": model_cfg.engine,
                "adapter": model_cfg.adapter,
            }
            if isinstance(shared, str) and shared in active:
                role_extra["shared_endpoint_with"] = shared
            endpoints[role_name] = RoleEndpoint(
                url=target_url,
                protocol=protocol,
                model_id=model_cfg.model_id,
                capabilities=tuple(model_cfg.capabilities),
                extra=role_extra,
            )
        return StackManifest(
            protocol_version=PROTOCOL_VERSION,
            stack=self._config.name,
            hardware=self._config.hardware.profile,
            roles=endpoints,
            extra=dict(extra or {}),
        )

    def describe(self) -> dict[str, Any]:
        """Return structured metadata describing this stack."""
        return {
            "stack": self.stack_name,
            "configured_name": self._config.name,
            "hardware": self._config.hardware.profile,
            "roles": sorted(self._config.models),
            "launch_roles": sorted(self.launch_roles()),
        }
