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

"""Orchestration utilities: launcher, supervisor, MPS, eviction, and metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ruainfer.orchestrator.eviction import (
        EvictionCoordinator,
        evict_oldest_round,
        trigger_http_evict,
    )
    from ruainfer.orchestrator.launcher import (
        ManifestHttpServer,
        StackLauncher,
        launch_stack,
        serve_from_args,
    )
    from ruainfer.orchestrator.metrics import (
        RequestMetrics,
        find_scheduler_log,
        parse_scheduler_stats_line,
    )
    from ruainfer.orchestrator.mps import CudaMpsController, CudaMpsManager
    from ruainfer.orchestrator.supervisor import (
        ProcessSpec,
        ProcessSupervisor,
        SupervisedProcess,
        create_short_ipc_dir,
        is_owned_process,
        pick_free_port,
        process_identity,
        stop_owned_processes,
        watch_parent_death,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CudaMpsController": ("ruainfer.orchestrator.mps", "CudaMpsController"),
    "CudaMpsManager": ("ruainfer.orchestrator.mps", "CudaMpsManager"),
    "EvictionCoordinator": ("ruainfer.orchestrator.eviction", "EvictionCoordinator"),
    "ManifestHttpServer": ("ruainfer.orchestrator.launcher", "ManifestHttpServer"),
    "ProcessSpec": ("ruainfer.orchestrator.supervisor", "ProcessSpec"),
    "ProcessSupervisor": ("ruainfer.orchestrator.supervisor", "ProcessSupervisor"),
    "RequestMetrics": ("ruainfer.orchestrator.metrics", "RequestMetrics"),
    "StackLauncher": ("ruainfer.orchestrator.launcher", "StackLauncher"),
    "SupervisedProcess": ("ruainfer.orchestrator.supervisor", "SupervisedProcess"),
    "create_short_ipc_dir": (
        "ruainfer.orchestrator.supervisor",
        "create_short_ipc_dir",
    ),
    "evict_oldest_round": ("ruainfer.orchestrator.eviction", "evict_oldest_round"),
    "find_scheduler_log": ("ruainfer.orchestrator.metrics", "find_scheduler_log"),
    "is_owned_process": ("ruainfer.orchestrator.supervisor", "is_owned_process"),
    "launch_stack": ("ruainfer.orchestrator.launcher", "launch_stack"),
    "parse_scheduler_stats_line": (
        "ruainfer.orchestrator.metrics",
        "parse_scheduler_stats_line",
    ),
    "pick_free_port": ("ruainfer.orchestrator.supervisor", "pick_free_port"),
    "process_identity": ("ruainfer.orchestrator.supervisor", "process_identity"),
    "serve_from_args": ("ruainfer.orchestrator.launcher", "serve_from_args"),
    "stop_owned_processes": (
        "ruainfer.orchestrator.supervisor",
        "stop_owned_processes",
    ),
    "trigger_http_evict": ("ruainfer.orchestrator.eviction", "trigger_http_evict"),
    "watch_parent_death": ("ruainfer.orchestrator.supervisor", "watch_parent_death"),
}

__all__ = [
    "CudaMpsController",
    "CudaMpsManager",
    "EvictionCoordinator",
    "ManifestHttpServer",
    "ProcessSpec",
    "ProcessSupervisor",
    "RequestMetrics",
    "StackLauncher",
    "SupervisedProcess",
    "create_short_ipc_dir",
    "evict_oldest_round",
    "find_scheduler_log",
    "is_owned_process",
    "launch_stack",
    "parse_scheduler_stats_line",
    "pick_free_port",
    "process_identity",
    "serve_from_args",
    "stop_owned_processes",
    "trigger_http_evict",
    "watch_parent_death",
]


def __getattr__(name: str) -> Any:
    """Resolve orchestrator exports lazily."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    from importlib import import_module

    module = import_module(module_name)
    return getattr(module, attr_name)
