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

"""Unit tests for ``ruainfer.cli`` entrypoints."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from ruainfer.cli import doctor, quantize, serve
from ruainfer.cli import main as cli_main


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main.main(["version"]) == 0
    assert "ruainfer 0.1.0" in capsys.readouterr().out


def test_cli_doctor_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = doctor.main(["--json", "--profile", "b300"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["profile"]["name"] == "b300"
    assert payload["profile"]["max_gpus"] == 1
    assert all(payload["core_dependencies"].values())


def test_cli_quantize_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    rc = quantize.main(
        [
            "--role",
            "planner",
            "--model",
            "Qwen/Qwen3.8-27B",
            "--output",
            "/tmp/out",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert "[dry-run] role=planner" in capsys.readouterr().out


def test_cli_serve_delegates_to_launcher(monkeypatch: pytest.MonkeyPatch) -> None:
    called: dict[str, object] = {}

    fake_launcher = SimpleNamespace(
        serve_from_args=lambda args: (
            called.update(
                {
                    "stack": args.stack,
                    "hardware": args.hardware,
                    "dry_run": args.dry_run,
                }
            )
            or 0
        )
    )
    monkeypatch.setitem(sys.modules, "ruainfer.orchestrator.launcher", fake_launcher)
    rc = serve.main(["--stack", "lento", "--hardware", "b300", "--dry-run"])
    assert rc == 0
    assert called == {"stack": "lento", "hardware": "b300", "dry_run": True}
