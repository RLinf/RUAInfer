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
    check_no_internal_paths,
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


def test_layout_allows_compat_strings_only_in_harness_module(tmp_path: Path) -> None:
    rpent_dir = tmp_path / "ruainfer" / "harnesses" / "rpent"
    rpent_dir.mkdir(parents=True)
    (tmp_path / "ruainfer" / "__init__.py").write_text(HEADER, encoding="utf-8")
    (tmp_path / "ruainfer" / "harnesses" / "__init__.py").write_text(
        HEADER, encoding="utf-8"
    )
    (rpent_dir / "__init__.py").write_text(HEADER, encoding="utf-8")
    compat_file = rpent_dir / "adapter.py"
    compat_file.write_text(
        HEADER
        + "METHODS = ('molmo.ground', 'sam3.segment', 'fast_perception.perceive')\n",
        encoding="utf-8",
    )
    assert check_boundaries_and_legacy_strings(tmp_path) == []

    # Forbidden rpent imports must still fail inside the compat harness module.
    compat_file.write_text(HEADER + "import rpent\n", encoding="utf-8")
    msgs = {f.message for f in check_boundaries_and_legacy_strings(tmp_path)}
    assert any("rpent" in m for m in msgs)


def test_layout_rejects_personal_home_and_cluster_paths(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True)
    leaked = "/".join(["", "home", "alice", "weights"])
    (cfg_dir / "bad.yaml").write_text(f"model: {leaked}\n", encoding="utf-8")
    findings = check_no_internal_paths(tmp_path)
    assert len(findings) == 1 and "forbidden internal" in findings[0].message
