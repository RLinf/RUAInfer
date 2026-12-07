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

"""Template ``RUAStack`` demonstrating extensible ``am_actor`` and ``custom`` roles.

Future embodied frameworks (e.g. closed-loop VLA policies, world-model actors,
or custom perception services) can subclass ``RUAStack`` and register themselves
without modifying ``ruainfer.core`` or ``ruainfer.protocol``.
"""

from __future__ import annotations

from ruainfer.core.roles import ModelRole
from ruainfer.stacks.base import RUAStack
from ruainfer.stacks.registry import register_stack


@register_stack("_template")
class TemplateStack(RUAStack):
    """Example stack pairing ``planner`` / ``observer`` with ``am_actor`` and ``custom``."""

    stack_name = "_template"
    required_roles = frozenset({ModelRole.PLANNER, ModelRole.AM_ACTOR})
    optional_roles = frozenset(
        {
            ModelRole.OBSERVER,
            ModelRole.GROUNDER,
            ModelRole.SEGMENTER,
            ModelRole.CUSTOM,
        }
    )
