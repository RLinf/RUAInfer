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

"""Unit tests for v3 startup timeout defaults, log capture, and tail diagnostics."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from ruainfer.cli import serve
from ruainfer.config import load_config
from ruainfer.core.errors import ConfigError
from ruainfer.orchestrator import launcher as launcher_mod
from ruainfer.orchestrator.supervisor import (
    DEFAULT_STARTUP_TIMEOUT_S,
    ProcessSpec,
    ProcessSupervisor,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_serve_cli_timeout_defaults_none_and_forwards_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg_path = REPO_ROOT / "configs" / "lento" / "a800_8gpu.yaml"
    captured: list[dict[str, object]] = []

    def _fake_launch(cfg, **kwargs) -> int:
        del cfg
        captured.append(dict(kwargs))
        return 0

    monkeypatch.setattr(launcher_mod, "launch_stack", _fake_launch)

    assert serve.main(["-c", str(cfg_path)]) == 0
    assert captured[-1]["timeout_s"] is None

    assert (
        serve.main(
            [
                "-c",
                str(cfg_path),
                "--timeout",
                "900",
                "--log-dir",
                str(tmp_path / "logs"),
            ]
        )
        == 0
    )
    assert captured[-1]["timeout_s"] == 900.0
    assert captured[-1]["log_dir"] == tmp_path / "logs"

    parsed_default = launcher_mod._build_parser().parse_args(["-c", str(cfg_path)])
    assert parsed_default.timeout is None


def test_stack_launcher_resolves_default_timeout_and_log_dir_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "lento" / "a800_8gpu.yaml")

    # Default 600s + RUAINFER_LOG_DIR override when output_dir is omitted.
    monkeypatch.delenv("RUAINFER_STARTUP_TIMEOUT_S", raising=False)
    monkeypatch.setenv("RUAINFER_LOG_DIR", str(tmp_path / "env_logs"))
    launcher = launcher_mod.StackLauncher(cfg, run_preflight=False, persist_state=False)

    recorded: dict[str, object] = {}

    def _fake_start_all(*, wait_ready: bool = True, timeout_s: float = 0.0) -> None:
        recorded["wait_ready"] = wait_ready
        recorded["timeout_s"] = timeout_s
        recorded["specs"] = [p.spec for p in launcher.supervisor.processes]

    monkeypatch.setattr(launcher.supervisor, "start_all", _fake_start_all)
    monkeypatch.setattr(
        launcher,
        "start_manifest_only",
        lambda **_: type("S", (), {"manifest": launcher.manifest})(),
    )

    launcher.start(wait_ready=True)
    assert recorded["timeout_s"] == DEFAULT_STARTUP_TIMEOUT_S == 600.0
    assert (tmp_path / "env_logs").is_dir()
    specs = recorded["specs"]
    assert isinstance(specs, list) and len(specs) == 3
    for spec in specs:
        assert spec.log_path == str(tmp_path / "env_logs" / f"{spec.name}.log")

    # $RUAINFER_STARTUP_TIMEOUT_S overrides default when timeout_s is None.
    monkeypatch.setenv("RUAINFER_STARTUP_TIMEOUT_S", "840")
    launcher2 = launcher_mod.StackLauncher(
        cfg, output_dir=tmp_path / "explicit", run_preflight=False, persist_state=False
    )
    monkeypatch.setattr(launcher2.supervisor, "start_all", _fake_start_all)
    monkeypatch.setattr(
        launcher2,
        "start_manifest_only",
        lambda **_: type("S", (), {"manifest": launcher2.manifest})(),
    )
    launcher2.start(wait_ready=True)
    assert recorded["timeout_s"] == 840.0

    with pytest.raises(ConfigError):
        launcher_mod._resolve_startup_timeout(0.0)


def test_supervisor_includes_log_tail_on_failure_and_kills_grandchildren(
    tmp_path: Path,
) -> None:
    fail_log = tmp_path / "fail.log"
    fail_script = (
        "import sys; print('fatal startup diagnostic marker', flush=True); sys.exit(2)"
    )
    sup = ProcessSupervisor(use_short_ipc=False)
    sup.add(
        ProcessSpec(
            name="failing-role",
            command=[sys.executable, "-c", fail_script],
            env=dict(os.environ),
            healthcheck_url="http://127.0.0.1:1/health",
            log_path=str(fail_log),
        )
    )
    with pytest.raises(RuntimeError, match="fatal startup diagnostic marker"):
        sup.start_all(wait_ready=True, timeout_s=5.0)

    gc_pid_file = tmp_path / "grandchild.pid"
    spawn_script = (
        "import subprocess, sys, time; "
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "open(sys.argv[1], 'w').write(str(gc.pid)); "
        "time.sleep(60)"
    )
    sup2 = ProcessSupervisor(use_short_ipc=False)
    sup2.add(
        ProcessSpec(
            name="group-parent",
            command=[sys.executable, "-c", spawn_script, str(gc_pid_file)],
            env=dict(os.environ),
        )
    )
    sup2.start_all(wait_ready=False, timeout_s=DEFAULT_STARTUP_TIMEOUT_S)
    deadline = time.monotonic() + 5.0
    while not gc_pid_file.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert gc_pid_file.exists()
    gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())

    sup2.stop_all(timeout_s=2.0)

    alive = True
    check_deadline = time.monotonic() + 3.0
    while time.monotonic() < check_deadline:
        try:
            os.kill(gc_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            alive = False
            break
    assert not alive
