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

"""Opt-in compatibility harness registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ruainfer.core.errors import ConfigError


def _attach_rpent(gateway: Any) -> None:
    from ruainfer.harnesses.rpent import attach_rpent_compat

    attach_rpent_compat(gateway)


_HARNESS_ATTACHERS: dict[str, Callable[[Any], None]] = {
    "rpent": _attach_rpent,
}
SUPPORTED_HARNESSES: tuple[str, ...] = tuple(_HARNESS_ATTACHERS)


def normalize_harness(harness: str | None) -> str | None:
    """Validate and normalize an optional ``--harness`` name."""
    cleaned = harness.strip().lower() if harness else ""
    if cleaned and cleaned not in _HARNESS_ATTACHERS:
        raise ConfigError(
            f"unsupported harness {harness!r}; supported: {SUPPORTED_HARNESSES}"
        )
    return cleaned or None


def attach_harness(gateway: Any, harness: str | None) -> None:
    """Attach an optional additive compatibility harness to ``gateway``."""
    name = normalize_harness(harness)
    if name is not None:
        _HARNESS_ATTACHERS[name](gateway)


__all__ = [
    "SUPPORTED_HARNESSES",
    "attach_harness",
    "normalize_harness",
]
