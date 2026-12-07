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

"""Pure role taxonomy for RUAInfer Protocol v1."""

from __future__ import annotations

from enum import Enum


class ModelRole(str, Enum):
    """Logical model roles served by a RUAInfer stack."""

    PLANNER = "planner"
    OBSERVER = "observer"
    GROUNDER = "grounder"
    SEGMENTER = "segmenter"
    AM_ACTOR = "am_actor"
    CUSTOM = "custom"


class RoleProtocol(str, Enum):
    """Transport protocol spoken by a role endpoint."""

    OPENAI_HTTP = "openai_http"
    ROLE_RPC = "role_rpc"


BUILTIN_ROLES: frozenset[ModelRole] = frozenset(
    {
        ModelRole.PLANNER,
        ModelRole.OBSERVER,
        ModelRole.GROUNDER,
        ModelRole.SEGMENTER,
    }
)

RESERVED_ROLES: frozenset[ModelRole] = frozenset(
    {
        ModelRole.AM_ACTOR,
        ModelRole.CUSTOM,
    }
)

OPENAI_HTTP_ROLES: frozenset[ModelRole] = frozenset(
    {
        ModelRole.PLANNER,
        ModelRole.OBSERVER,
    }
)

ROLE_RPC_ROLES: frozenset[ModelRole] = frozenset(
    {
        ModelRole.GROUNDER,
        ModelRole.SEGMENTER,
        ModelRole.AM_ACTOR,
        ModelRole.CUSTOM,
    }
)


def parse_role(value: ModelRole | str) -> ModelRole:
    """Parse a string or ModelRole into a validated ModelRole.

    Args:
        value: Role enum or string identifier.

    Returns:
        Validated ModelRole enum member.

    Raises:
        ValueError: If value does not correspond to a valid ModelRole.
    """
    if isinstance(value, ModelRole):
        return value
    normalized = str(value).strip().lower()
    try:
        return ModelRole(normalized)
    except ValueError as exc:
        raise ValueError(f"unknown model role: {value!r}") from exc


def default_protocol_for_role(role: ModelRole | str) -> RoleProtocol:
    """Return the default wire protocol for a given role.

    Args:
        role: Logical role enum or string.

    Returns:
        RoleProtocol.OPENAI_HTTP for planner/observer, RoleProtocol.ROLE_RPC otherwise.
    """
    parsed = parse_role(role)
    if parsed in OPENAI_HTTP_ROLES:
        return RoleProtocol.OPENAI_HTTP
    return RoleProtocol.ROLE_RPC
