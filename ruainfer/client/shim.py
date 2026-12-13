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

"""Client helpers for roles served through the LocalControlShim.

Pass ``shim_headers(...)`` as ``extra_headers`` of an OpenAI SDK call. A 409 / 502 body,
or the ``error`` event of a cut stream, maps to ``ShimRejectedError`` through
``raise_for_shim_error`` (for example on ``openai.APIStatusError.body``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ruainfer.core.errors import ShimRejectedError

SHIM_ERROR_TYPES = frozenset({"stale_dropped", "epoch_fenced", "upstream_error"})


def shim_headers(
    session: str,
    *,
    epoch: int | None = None,
    obs_seq: int | None = None,
    supersede_group: str | None = None,
) -> dict[str, str]:
    """Return the ``X-RUA-*`` headers that enable Latest-Wins and Control-Epoch."""
    headers = {"X-RUA-Session": session}
    if epoch is not None:
        headers["X-RUA-Epoch"] = str(int(epoch))
    if obs_seq is not None:
        headers["X-RUA-Obs-Seq"] = str(int(obs_seq))
    if supersede_group is not None:
        headers["X-RUA-Supersede-Group"] = supersede_group
    return headers


def raise_for_shim_error(payload: Any) -> None:
    """Raise ``ShimRejectedError`` when ``payload`` is a shim termination body."""
    if not isinstance(payload, Mapping):
        return
    err = payload.get("error", payload)
    if not isinstance(err, Mapping) or err.get("type") not in SHIM_ERROR_TYPES:
        return
    raise ShimRejectedError(
        str(err["type"]),
        superseded_by=err.get("superseded_by"),
        message=str(err.get("message") or ""),
    )
