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

"""Enforce RUAInfer package layout, copyright headers, lazy exports, and boundaries."""

from __future__ import annotations

import argparse
import ast
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
COPYRIGHT_RE = re.compile(r"Copyright 20\d{2} The (RUAInfer|RPent) Authors\.")
FORBIDDEN_IMPORTS = frozenset({"rpent", "robots"})
HEAVY_GPU_ROOTS = frozenset({"torch", "vllm", "sglang"})
LEGACY_RPC_PREFIXES = ("molmo.", "fast_perception.", "sam3.")
# Opt-in compatibility harness modules permitted to declare external RPC method names.
# Forbidden imports (rpent/robots) and lazy GPU import rules still apply everywhere.
COMPAT_HARNESS_MODULES = frozenset({("ruainfer", "harnesses", "rpent.py")})
FORBIDDEN_INTERNAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/home/[A-Za-z0-9._-]+/"),
    re.compile(r"/Users/[A-Za-z0-9._-]+/"),
    re.compile(r"/mnt/(?:nvme|public)/"),
    re.compile(r"\bnicsefc\b"),
)
_INTERNAL_SCAN_SUFFIXES = frozenset(
    {".py", ".sh", ".yaml", ".yml", ".json", ".rst", ".md", ".toml"}
)
_FILENAME_SUFFIXES = (
    ".pt",
    ".pth",
    ".bin",
    ".safetensors",
    ".onnx",
    ".engine",
    ".yaml",
    ".yml",
    ".json",
    ".py",
    ".so",
)

ERROR = "error"
WARNING = "warning"


@dataclass(frozen=True)
class Finding:
    """One layout or boundary violation."""

    path: Path
    line: int
    message: str
    level: str = ERROR


def _iter_files(root: Path, subdirs: tuple[str, ...], suffix: str) -> list[Path]:
    results: list[Path] = []
    for sub in subdirs:
        base = root / sub
        if not base.is_dir():
            continue
        for path in sorted(base.rglob(f"*{suffix}")):
            if path.name.startswith(".") or "__pycache__" in path.parts:
                continue
            results.append(path)
    return results


def _is_type_checking(test: ast.expr) -> bool:
    return isinstance(test, ast.Name) and test.id == "TYPE_CHECKING"


def _is_lazy_root_statement(node: ast.stmt) -> bool:
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
        return isinstance(node.value.value, str)
    if isinstance(node, ast.ImportFrom):
        return node.module in {"__future__", "typing"}
    if isinstance(node, ast.Assign):
        return all(
            isinstance(target, ast.Name)
            and target.id in {"__version__", "__all__", "_LAZY_EXPORTS"}
            for target in node.targets
        )
    if isinstance(node, ast.AnnAssign):
        return isinstance(node.target, ast.Name) and node.target.id in {
            "__version__",
            "__all__",
            "_LAZY_EXPORTS",
        }
    if isinstance(node, ast.FunctionDef):
        return node.name == "__getattr__"
    if isinstance(node, ast.If):
        return (
            _is_type_checking(node.test)
            and not node.orelse
            and all(
                isinstance(child, (ast.Import, ast.ImportFrom)) for child in node.body
            )
        )
    return False


def _literal_import_target(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        name = func.id
    elif isinstance(func, ast.Attribute):
        name = func.attr
    else:
        return None
    if name not in {"import_module", "__import__"}:
        return None
    if (
        node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        return node.args[0].value
    return None


def _is_legacy_rpc_string(value: str) -> bool:
    for prefix in LEGACY_RPC_PREFIXES:
        if prefix in value and not value.endswith(_FILENAME_SUFFIXES):
            return True
    return False


def check_copyright_headers(root: Path) -> list[Finding]:
    """Verify every ``.py`` and ``.sh`` file carries an Apache-2.0 header."""
    findings: list[Finding] = []
    py_files = _iter_files(root, ("ruainfer", "tests", "scripts"), ".py")
    setup_py = root / "setup.py"
    if setup_py.is_file():
        py_files.append(setup_py)
    sh_files = _iter_files(root, ("ruainfer", "tests", "scripts"), ".sh")
    install_sh = root / "ruainfer-install.sh"
    if install_sh.is_file():
        sh_files.append(install_sh)

    for path in [*py_files, *sh_files]:
        try:
            head = path.read_text(encoding="utf-8")[:4096]
        except (OSError, UnicodeDecodeError):
            continue
        if not COPYRIGHT_RE.search(head):
            findings.append(
                Finding(
                    path,
                    1,
                    "missing Apache-2.0 copyright notice (CPY001)",
                )
            )
    return findings


def check_package_inits(root: Path) -> list[Finding]:
    """Verify every Python directory under ``ruainfer/`` and ``tests/unit_tests/`` has ``__init__.py``."""
    findings: list[Finding] = []
    for sub in ("ruainfer", "tests/unit_tests"):
        base = root / sub
        if not base.is_dir():
            continue
        dirs_with_py: set[Path] = set()
        for py_file in base.rglob("*.py"):
            if "__pycache__" in py_file.parts or py_file.name.startswith("."):
                continue
            dirs_with_py.add(py_file.parent)
        for directory in sorted(dirs_with_py):
            if not (directory / "__init__.py").is_file():
                findings.append(
                    Finding(
                        directory,
                        0,
                        "package directory containing .py files must define __init__.py",
                    )
                )
    return findings


def check_lazy_top_level(root: Path) -> list[Finding]:
    """Verify ``ruainfer/__init__.py`` only exports lazily via ``__getattr__``."""
    findings: list[Finding] = []
    init_path = root / "ruainfer" / "__init__.py"
    if not init_path.is_file():
        return [Finding(init_path, 0, "missing ruainfer/__init__.py")]
    try:
        tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    except (OSError, SyntaxError, UnicodeDecodeError) as exc:
        return [Finding(init_path, 0, f"failed to parse ruainfer/__init__.py: {exc}")]

    for node in tree.body:
        if not _is_lazy_root_statement(node):
            findings.append(
                Finding(
                    init_path,
                    node.lineno,
                    "ruainfer/__init__.py must stay lazy; export via __getattr__",
                )
            )
    return findings


def check_boundaries_and_legacy_strings(root: Path) -> list[Finding]:
    """Enforce zero ``rpent``/``robots`` imports, no eager GPU imports, and no legacy RPC strings."""
    findings: list[Finding] = []
    for path in _iter_files(root, ("ruainfer",), ".py"):
        try:
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=str(path))
        except (OSError, SyntaxError, UnicodeDecodeError) as exc:
            findings.append(Finding(path, 0, f"failed to parse Python file: {exc}"))
            continue

        rel_parts = path.relative_to(root).parts
        in_kernels = (
            len(rel_parts) >= 3
            and rel_parts[:3] == ("ruainfer", "engines", "kernels")
            and path.name != "__init__.py"
        )

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in FORBIDDEN_IMPORTS:
                        findings.append(
                            Finding(
                                path,
                                node.lineno,
                                f"forbidden import {alias.name!r} inside ruainfer/",
                            )
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                if top in FORBIDDEN_IMPORTS:
                    findings.append(
                        Finding(
                            path,
                            node.lineno,
                            f"forbidden import {node.module!r} inside ruainfer/",
                        )
                    )
            elif isinstance(node, ast.Call):
                target = _literal_import_target(node)
                if target is not None and target.split(".", 1)[0] in FORBIDDEN_IMPORTS:
                    findings.append(
                        Finding(
                            path,
                            node.lineno,
                            f"forbidden dynamic import {target!r} inside ruainfer/",
                        )
                    )
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and rel_parts not in COMPAT_HARNESS_MODULES
            ):
                if _is_legacy_rpc_string(node.value):
                    findings.append(
                        Finding(
                            path,
                            node.lineno,
                            f"forbidden legacy RPC string {node.value!r} inside ruainfer/",
                        )
                    )

        if in_kernels:
            continue

        # Check module top-level statements for eager GPU runtime imports.
        for stmt in tree.body:
            if isinstance(stmt, ast.If) and _is_type_checking(stmt.test):
                continue
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    top = alias.name.split(".", 1)[0]
                    if top in HEAVY_GPU_ROOTS:
                        findings.append(
                            Finding(
                                path,
                                stmt.lineno,
                                f"eager top-level import of {top!r}; import lazily inside functions",
                            )
                        )
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                top = stmt.module.split(".", 1)[0]
                if top in HEAVY_GPU_ROOTS:
                    findings.append(
                        Finding(
                            path,
                            stmt.lineno,
                            f"eager top-level import of {top!r}; import lazily inside functions",
                        )
                    )
    return findings


def check_no_internal_paths(root: Path) -> list[Finding]:
    """Reject leaked cluster paths, internal hostnames, and personal usernames."""
    findings: list[Finding] = []
    scan_roots = (
        root / "ruainfer",
        root / "configs",
        root / "scripts",
        root / "docs",
        root / "benchmarks",
        root / "tests",
        root / ".github",
    )
    extra_files = (
        root / "README.md",
        root / "README.zh-CN.md",
        root / "CONTRIBUTING.md",
        root / "CONTRIBUTING.zh-CN.md",
        root / "pyproject.toml",
    )
    self_path = (root / "tests" / "tooling" / "layout.py").resolve()

    candidates: list[Path] = []
    for base in scan_roots:
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if (
                path.is_file()
                and path.suffix in _INTERNAL_SCAN_SUFFIXES
                and "__pycache__" not in path.parts
                and path.resolve() != self_path
            ):
                candidates.append(path)
    for extra in extra_files:
        if extra.is_file():
            candidates.append(extra)

    for path in sorted(set(candidates)):
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for pat in FORBIDDEN_INTERNAL_PATTERNS:
                if (match := pat.search(line)) is not None:
                    findings.append(
                        Finding(
                            path,
                            lineno,
                            f"forbidden internal path/identifier {match.group(0)!r}",
                        )
                    )
    return findings


def main(argv: list[str] | None = None) -> int:
    """Run all RUAInfer layout and boundary checks under ``--root``."""
    parser = argparse.ArgumentParser(
        prog="tests.tooling.layout",
        description="Check copyright headers, __init__.py files, lazy exports, and import boundaries.",
    )
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    findings = (
        check_copyright_headers(root)
        + check_package_inits(root)
        + check_lazy_top_level(root)
        + check_boundaries_and_legacy_strings(root)
        + check_no_internal_paths(root)
    )
    unique = list({(f.path, f.line, f.level, f.message): f for f in findings}.values())
    for finding in unique:
        location = (
            finding.path.relative_to(root)
            if finding.path.is_relative_to(root)
            else finding.path
        )
        suffix = f":{finding.line}" if finding.line else ""
        print(f"{location}{suffix}: {finding.level}: {finding.message}")
    errors = [f for f in unique if f.level == ERROR]
    if errors:
        print(f"{len(errors)} layout violation(s)", file=sys.stderr)
        return 1
    print("layout ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
