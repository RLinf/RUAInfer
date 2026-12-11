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

"""Pure-CPU unit tests for ``ruainfer.orchestrator``."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx
import pytest

from ruainfer.client import RUAInferClient
from ruainfer.core.config import HardwareConfig, ModelConfig, MpsConfig
from ruainfer.core.roles import ModelRole
from ruainfer.gateways import OpenAIHttpGateway
from ruainfer.models import QwenVLMAdapter
from ruainfer.orchestrator import (
    CudaMpsManager,
    EvictionCoordinator,
    ManifestHttpServer,
    ProcessSpec,
    ProcessSupervisor,
    RequestMetrics,
    StackLauncher,
    create_short_ipc_dir,
    evict_oldest_round,
    is_owned_process,
    parse_scheduler_stats_line,
    pick_free_port,
    process_identity,
    stop_owned_processes,
)
from ruainfer.orchestrator.supervisor import (
    UNIX_SOCKET_MAX_PATH_BYTES,
    apply_short_ipc_env,
)
from ruainfer.stacks import LentoStack


def test_mps_manager_commands_and_env() -> None:
    assert CudaMpsManager.build_start_command() == ["nvidia-cuda-mps-control", "-d"]
    assert CudaMpsManager.build_stop_command() == ["nvidia-cuda-mps-control"]

    hw_on = HardwareConfig(
        profile="b300",
        gpu_ids=[0],
        mps=MpsConfig(
            enabled=True,
            active_thread_percentage=100,
            pipe_directory="/tmp/test-mps-pipe",
            log_directory="/tmp/test-mps-log",
        ),
    )
    mgr = CudaMpsManager.from_hardware(hw_on)
    dry = mgr.start(dry_run=True)
    assert dry["enabled"] is True
    assert dry["command"] == ["nvidia-cuda-mps-control", "-d"]

    env_role = mgr.env_for_role(
        active_thread_percentage=40,
        base_env={"PATH": "/usr/bin"},
    )
    assert env_role["CUDA_VISIBLE_DEVICES"] == "0"
    assert env_role["CUDA_MPS_PIPE_DIRECTORY"] == "/tmp/test-mps-pipe"
    assert env_role["CUDA_MPS_LOG_DIRECTORY"] == "/tmp/test-mps-log"
    assert env_role["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "40"

    with pytest.raises(ValueError):
        mgr.env_for_role(active_thread_percentage=120)

    hw_off = HardwareConfig(
        profile="rtx4090", gpu_ids=[0], mps=MpsConfig(enabled=False)
    )
    mgr_off = CudaMpsManager.from_hardware(hw_off)
    env_off = mgr_off.env_for_role(
        base_env={
            "CUDA_MPS_PIPE_DIRECTORY": "/old",
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "50",
        }
    )
    assert "CUDA_MPS_PIPE_DIRECTORY" not in env_off
    assert "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE" not in env_off


def test_supervisor_short_ipc_and_ownership(monkeypatch: pytest.MonkeyPatch) -> None:
    with create_short_ipc_dir() as ipc_path:
        assert len(ipc_path.encode("utf-8")) < UNIX_SOCKET_MAX_PATH_BYTES - 20
        env = apply_short_ipc_env({"FOO": "bar"}, ipc_path)
        assert env["TMPDIR"] == ipc_path
        assert env["VLLM_RPC_BASE_PATH"] == ipc_path

    ident = process_identity(os.getpid())
    assert ident is not None
    assert ident["pid"] == os.getpid()
    assert str(ident["start_ticks"]).isdigit()

    monkeypatch.setattr(
        "ruainfer.orchestrator.supervisor.process_identity",
        lambda pid: {
            "pid": pid,
            "start_ticks": "42",
            "cmdline": "python -m ruainfer.orchestrator.launcher --port 28320",
        },
    )
    assert is_owned_process(
        {
            "pid": 123,
            "start_ticks": "42",
            "match_token": "ruainfer.orchestrator.launcher",
            "port": 28320,
        }
    )
    assert not is_owned_process({"pid": 123, "start_ticks": "99", "port": 28320})

    def fail_kill(*args: object) -> None:
        raise AssertionError("must not signal unowned PID")

    monkeypatch.setattr("ruainfer.orchestrator.supervisor.os.kill", fail_kill)
    monkeypatch.setattr("ruainfer.orchestrator.supervisor.os.killpg", fail_kill)
    stop_res = stop_owned_processes([{"pid": 999999, "start_ticks": "1"}])
    assert stop_res["stopped_owned_pids"] == []
    assert stop_res["absent_or_identity_mismatch_pids"] == [999999]


def test_supervisor_launches_and_stops_real_subprocess() -> None:
    port = pick_free_port()
    script = (
        "import http.server, json, signal, sys;"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "  def log_message(self, *a): pass\n"
        "  def do_GET(self):\n"
        "    b = json.dumps({'ok': True}).encode()\n"
        "    self.send_response(200); self.send_header('Content-Length', len(b)); self.end_headers(); self.wfile.write(b)\n"
        f"http.server.ThreadingHTTPServer(('127.0.0.1', {port}), H).serve_forever()"
    )
    sup = ProcessSupervisor(use_short_ipc=True)
    sup.add(
        ProcessSpec(
            name="tiny-http",
            command=[sys.executable, "-c", script],
            env=dict(os.environ),
            healthcheck_url=f"http://127.0.0.1:{port}/health",
            port=port,
        )
    )
    with sup:
        sup.start_all(wait_ready=True, timeout_s=10.0)
        assert sup.processes[0].pid is not None
        assert sup.processes[0].poll() is None
    assert sup.processes[0].pid is None


def test_eviction_whole_round_and_http_forward() -> None:
    body = {
        "instructions": "system rules",
        "input": [
            {"role": "user", "content": "round 1"},
            {"role": "assistant", "content": "call", "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "call_id": "c1", "content": "obs 1"},
            {"role": "user", "content": "round 2"},
        ],
    }
    evicted, dropped = evict_oldest_round(body)
    assert dropped == 3
    assert evicted["input"] == [{"role": "user", "content": "round 2"}]

    with pytest.raises(ValueError):
        evict_oldest_round(evicted)

    broken = {
        "messages": [
            {"role": "user", "content": "r1"},
            {"role": "assistant", "tool_calls": [{"id": "c2"}]},
            {"role": "user", "content": "r2"},
            {"role": "tool", "tool_call_id": "c2", "content": "late"},
        ]
    }
    with pytest.raises(ValueError):
        evict_oldest_round(broken)

    gw = OpenAIHttpGateway(
        QwenVLMAdapter(ModelConfig(role=ModelRole.PLANNER, model_id="qwen", port=0))
    )
    coord = EvictionCoordinator()
    with gw:
        res = coord.evict_endpoint("planner", gw.url, episode_id="ep-7", turn=2)
        assert res["ok"] is True
        assert len(coord.history()) == 1


def test_request_metrics_and_scheduler_span_join(tmp_path: Path) -> None:
    sched_log = tmp_path / "sched.log"
    sched_log.write_text(
        "ReqTimeStats(rid=req-1, input_len=500, cached_input_len=400, "
        "output_len=32, foo=1, prefill_ms=11.5, decode_ms=22.25)\n",
        encoding="utf-8",
    )
    parsed = parse_scheduler_stats_line(sched_log.read_text())
    assert parsed is not None and parsed["cached"] == 400

    metrics = RequestMetrics(output_dir=tmp_path, scheduler_log=sched_log)
    row = metrics.record("planner", 1, request_id="req-1", latency_ms=34.0)
    assert row["prompt_tokens"] == 500
    assert row["cached_tokens"] == 400
    assert row["prefill_ms"] == 11.5
    metrics.record("grounder", 1, latency_ms=12.0)
    summary = metrics.summary()
    assert summary["total_requests"] == 2
    assert summary["roles"]["planner"]["cached_tokens"] == 400
    metrics.close()

    jsonl = (tmp_path / "inference_requests.jsonl").read_text().splitlines()
    assert len(jsonl) == 2
    assert json.loads(jsonl[0])["role"] == "planner"


def test_stack_launcher_children_inherit_parent_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/rocm/lib")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "99")
    cfg = LentoStack.default_config("h100")
    cfg.gateway_port = 0
    launcher = StackLauncher(cfg)
    monkeypatch.setattr(launcher.supervisor, "start_all", lambda **_: None)
    monkeypatch.setattr(launcher, "start_manifest_only", lambda: None)
    launcher.start(wait_ready=False)

    procs = launcher.supervisor.processes
    assert procs
    for proc in procs:
        assert proc.spec.env["LD_LIBRARY_PATH"] == "/opt/rocm/lib"
        assert proc.spec.env["CUDA_VISIBLE_DEVICES"] != "99"


@pytest.mark.parametrize("hardware", ["b300", "h100", "a800"])
def test_stack_launcher_dry_run_and_manifest_discovery(hardware: str) -> None:
    cfg = LentoStack.default_config(hardware)
    cfg.gateway_port = 0
    launcher = StackLauncher(cfg)
    plan = launcher.build_plan()

    assert plan["stack"]["stack"] == "lento"
    assert plan["mps"]["enabled"] is (hardware == "b300")
    assert len(plan["processes"]) == 3  # planner, grounder, segmenter (observer shared)
    assert set(plan["manifest"]["roles"]) == {
        "planner",
        "observer",
        "grounder",
        "segmenter",
    }

    with launcher.start_manifest_only() as srv:
        assert isinstance(srv, ManifestHttpServer)
        resp = httpx.get(srv.manifest_url, trust_env=False)
        assert resp.status_code == 200
        with RUAInferClient.from_url(srv.url) as client:
            assert client.manifest.stack == "lento"
            assert client.manifest.hardware == hardware
            assert client.manifest.require_role("observer").url == (
                client.manifest.require_role("planner").url
            )
