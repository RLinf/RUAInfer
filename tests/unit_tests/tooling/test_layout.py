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

"""Unit tests for ``tests.tooling.layout`` enforcement rules."""

from __future__ import annotations

from pathlib import Path

from tests.tooling.layout import (
    check_boundaries_and_legacy_strings,
    check_copyright_headers,
    check_lazy_top_level,
    check_package_inits,
)

HEADER = "# Copyright 2026 The RUAInfer Authors.\n"


def test_layout_detects_violations(tmp_path: Path) -> None:
    pkg = tmp_path / "ruainfer" / "sub"
    pkg.mkdir(parents=True)
    (tmp_path / "ruainfer" / "__init__.py").write_text(
        HEADER + "import torch\n", encoding="utf-8"
    )
    (pkg / "bad.py").write_text(
        "import rpent\nimport torch\nMETHOD = 'molmo.ground'\n",
        encoding="utf-8",
    )

    assert len(check_copyright_headers(tmp_path)) == 1
    assert len(check_package_inits(tmp_path)) == 1
    assert len(check_lazy_top_level(tmp_path)) == 1
    boundary_msgs = {f.message for f in check_boundaries_and_legacy_strings(tmp_path)}
    assert any("rpent" in m for m in boundary_msgs)
    assert any("molmo." in m for m in boundary_msgs)
    assert any("torch" in m for m in boundary_msgs)
