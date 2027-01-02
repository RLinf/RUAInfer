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

"""Test the Ultrafast Lento backend without CUDA."""

import sys
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ruainfer.config import build_deployment_plan, load_config
from ruainfer.core.errors import ConfigError
from ruainfer.engines import get_engine
from ruainfer.engines.ultrafast.worker import _load_runtime, _prepare_peers
from ruainfer.orchestrator.launcher import StackLauncher, manifest_from_deployment_plan

PRESET = Path(__file__).resolve().parents[3] / "configs/lento/a800_8gpu_ultrafast.yaml"


def test_one_worker_four_roles():
    """Check one command and separate role protocols."""
    assert get_engine("ultrafast").supports_speculative_decoding
    plan = build_deployment_plan(load_config(PRESET))
    assert list(plan.endpoints) == ["lento"]
    worker = plan.endpoints["lento"]
    assert worker.argv[0] == "bash"
    assert Path(worker.argv[1]).is_file()
    assert worker.argv[2:] == [
        "--port",
        "26793",
        "--grounder-port",
        "28320",
        "--segmenter-port",
        "29324",
    ]
    assert worker.metadata["gpu_memory_utilization"] == 0.85
    assert worker.env["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
    roles = manifest_from_deployment_plan(plan).roles
    assert roles["planner"].url == roles["observer"].url == "http://127.0.0.1:26793/v1"
    assert "kv_eviction" not in roles["planner"].capabilities
    assert roles["grounder"].url == "http://127.0.0.1:28320"
    assert roles["segmenter"].url == "http://127.0.0.1:29324"
    assert roles["grounder"].protocol == roles["segmenter"].protocol == "role_rpc"


@pytest.mark.parametrize("port", [8080, 26793, 29324, 70000])
def test_collision(port):
    """Reject ambiguous or invalid listeners."""
    config = load_config(PRESET)
    config.endpoints["lento"].options["grounder_port"] = port
    with pytest.raises(ConfigError):
        build_deployment_plan(config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("tp", 4),
        ("dtype", "float16"),
        ("max_model_len", 65536),
        ("gpu_memory_utilization", 0.95),
    ],
)
def test_fixed_contract(field, value):
    """Refuse configurations incompatible with the compiled graphs."""
    config = load_config(PRESET)
    setattr(config.endpoints["lento"], field, value)
    with pytest.raises(ConfigError):
        build_deployment_plan(config)


def test_fixed_draft():
    """Only seven draft tokens fit the eight-row verify graph."""
    config = load_config(PRESET)
    config.endpoints["lento"].speculative.num_tokens = 8
    with pytest.raises(ConfigError):
        build_deployment_plan(config)


def test_preflight(monkeypatch, tmp_path):
    """A dry run works without the external checkout. Live plans require it."""
    monkeypatch.delenv("ULTRAFAST_LENTO_ROOT", raising=False)
    config = load_config(PRESET)
    assert not get_engine("ultrafast").is_available()
    build_deployment_plan(config)
    with pytest.raises(ConfigError, match="ULTRAFAST_LENTO_ROOT"):
        build_deployment_plan(config, run_preflight=True)
    for file in ("scripts/env.sh", ".vla/config.sh", ".vla/current/x07.json"):
        path = tmp_path / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# fixture")
    monkeypatch.setenv("ULTRAFAST_LENTO_ROOT", str(tmp_path))
    assert get_engine("ultrafast").is_available()
    build_deployment_plan(config, run_preflight=True)


def test_whole_worker_only():
    """Prevent a partial role selection from silently loading all models."""
    launcher = StackLauncher(load_config(PRESET), roles=["planner"])
    with pytest.raises(ConfigError, match="four Lento roles"):
        launcher.build_deployment_plan(run_preflight=False)


def test_native_protocol_only():
    """Keep the optional compatibility harness out of this worker."""
    launcher = StackLauncher(load_config(PRESET), harness="rpent")
    with pytest.raises(ConfigError, match="--harness"):
        launcher.build_deployment_plan(run_preflight=False)


def test_custom_rpc_ports():
    """Keep worker arguments and role discovery in sync."""
    config = load_config(PRESET)
    config.endpoints["lento"].options.update(grounder_port=4567, segmenter_port=4568)
    plan = build_deployment_plan(config)
    for role, port in (("grounder", "4567"), ("segmenter", "4568")):
        assert plan.endpoints["lento"].get_cli_option(f"--{role}-port") == port
        assert plan.roles[role].healthcheck_url == f"http://127.0.0.1:{port}/health"


@pytest.mark.parametrize("fail_warmup", [False, True])
def test_engine_only_warmup_and_cleanup(monkeypatch, tmp_path, fail_warmup):
    """Exercise the worker with fake models and a failing graph capture."""

    class Runtime:
        def __init__(self, *args):
            raise AssertionError("Integrated client initialization is forbidden")

        def warmup(self):
            if fail_warmup:
                raise RuntimeError("capture failed")

    server = SimpleNamespace(
        Runtime=Runtime,
        WORK=tmp_path,
        Points=Mock(),
        Map=Mock(),
        Rolling=Mock(),
        Shared=Mock(),
        CHUNK=4096,
        BUCKET=1024,
        BLOCK=256,
    )
    launcher = SimpleNamespace(server=server, TargetPlanner=Mock())
    monkeypatch.setitem(sys.modules, "gap_rope", SimpleNamespace(prepare=Mock()))
    optimized = Mock()
    monkeypatch.setitem(
        sys.modules, "prefill.runtime", SimpleNamespace(OptimizedRuntime=optimized)
    )
    with ExitStack() as stack:
        if fail_warmup:
            with pytest.raises(RuntimeError, match="capture failed"):
                _load_runtime(launcher, stack)
            optimized.return_value.prepare_molmo.assert_not_called()
        else:
            runtime = _load_runtime(launcher, stack)
            assert runtime.integrated is None
            runtime.rolling.warm_chunk.assert_called_once()
            runtime.a800.prepare_molmo.assert_called_once()
    planner = launcher.TargetPlanner.return_value
    planner.observer_engine.return_value.close.assert_called_once()
    server.Map.return_value.adapter.close.assert_called_once()
    server.Points.return_value.close.assert_called_once()
    planner.close.assert_called_once()


def test_allocator_peer_setup():
    """Prime all directed rank pairs before capture and reject missing links."""
    torch = Mock()
    torch.cuda.device_count.return_value = 8
    torch.cuda.device.side_effect = lambda rank: nullcontext()
    buffers = [Mock() for _ in range(8)]
    torch.zeros.side_effect = lambda size, device: buffers[device]
    _prepare_peers(torch)
    for rank, target in enumerate(buffers):
        assert [args.args[0] for args in target.copy_.call_args_list] == [
            src for peer, src in enumerate(buffers) if peer != rank
        ]
    assert torch.cuda.synchronize.call_count == 8
    torch.cuda.can_device_access_peer.return_value = False
    with pytest.raises(RuntimeError, match="cannot access"):
        _prepare_peers(torch)
