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

"""RUAInfer v3 stack launcher and discovery manifest HTTP control plane."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from ruainfer.config import (
    DeploymentPlan,
    RUAInferConfig,
    build_deployment_plan,
    load_config,
)
from ruainfer.core.errors import ConfigError
from ruainfer.core.manifest import MANIFEST_PATH, RoleEndpoint, StackManifest
from ruainfer.core.roles import OPENAI_HTTP_ROLES, RoleProtocol, parse_role
from ruainfer.orchestrator.eviction import EvictionCoordinator
from ruainfer.orchestrator.metrics import RequestMetrics
from ruainfer.orchestrator.mps import CudaMpsManager
from ruainfer.orchestrator.state import (
    EndpointProcessState,
    StackRuntimeState,
    get_log_dir,
    load_stack_state,
    remove_stack_state,
    write_stack_state,
)
from ruainfer.orchestrator.supervisor import (
    ProcessSpec,
    ProcessSupervisor,
    process_identity,
)
from ruainfer.plugins.base import RuntimeProbe
from ruainfer.session.control import SessionControlManager
from ruainfer.session.observation_store import ObservationStore
from ruainfer.utils.rpc.codec import (
    JSON_CONTENT_TYPE,
    ShmReaderCache,
    decode_payload,
    encode_payload,
    negotiate_accept_content_type,
)

logger = logging.getLogger("ruainfer.launcher")


class _ManifestRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler for manifest discovery, health, and admin shutdown."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_envelope(self, status: int, payload: dict[str, Any]) -> None:
        media_type = negotiate_accept_content_type(
            self.headers.get("Accept"), default=JSON_CONTENT_TYPE
        )
        body = encode_payload(payload, content_type=media_type)
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _read_body_envelope(self) -> dict[str, Any]:
        raw_len = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(raw_len) if raw_len > 0 else b"{}"
        srv: ManifestHttpServer = self.server.owner  # type: ignore[attr-defined]
        content_type = self.headers.get("Content-Type", JSON_CONTENT_TYPE)
        data = decode_payload(raw, content_type=content_type, shm_reader=srv.shm_reader)
        if not isinstance(data, dict):
            raise ValueError("request body must decode to a mapping")
        return data

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        srv: ManifestHttpServer = self.server.owner  # type: ignore[attr-defined]
        if path == MANIFEST_PATH:
            self._send_json(200, srv.manifest.to_dict())
            return
        if path == "/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "stack": srv.manifest.stack,
                    "hardware": srv.manifest.hardware,
                    "roles": sorted(srv.manifest.roles),
                    "capabilities": list(srv.manifest.extra.get("capabilities", [])),
                },
            )
            return
        if path == "/v1/ruainfer/metrics":
            summary = srv.metrics.summary()
            summary["observation_store"] = srv.observation_store.stats()
            summary["session_control"] = srv.session_control.stats()
            summary["gateways"] = {
                name: gw.metrics()
                for name, gw in srv.role_gateways.items()
                if hasattr(gw, "metrics")
            }
            self._send_json(200, summary)
            return
        if path.startswith("/v1/ruainfer/observations/") and path.endswith("/window"):
            sid = urllib.parse.unquote(
                path[len("/v1/ruainfer/observations/") : -len("/window")].strip("/")
            )
            qs = urllib.parse.parse_qs(parsed.query)
            length = int(qs.get("length", ["8"])[0])
            stride = int(qs.get("stride", ["1"])[0])
            camera = qs.get("camera", [None])[0]
            fps_str = qs.get("target_fps", [None])[0]
            target_fps = float(fps_str) if fps_str else None
            include_frames = qs.get("include_frames", ["0"])[0] in {"1", "true", "True"}
            window = srv.observation_store.get_window(
                sid,
                length=length,
                stride=stride,
                camera=camera,
                target_fps=target_fps,
                include_frames=include_frames,
            )
            self._send_envelope(200, {"session_id": sid, "window": window})
            return
        self._send_json(
            404,
            {"error": {"code": "not_found", "message": f"unknown path {path!r}"}},
        )

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        srv: ManifestHttpServer = self.server.owner  # type: ignore[attr-defined]
        try:
            body = self._read_body_envelope()
        except Exception as exc:
            self._send_json(
                400, {"error": {"code": "bad_request", "message": str(exc)}}
            )
            return

        if path == "/v1/ruainfer/observations":
            session_id = str(body.get("session_id") or "default")
            frames = body.get("frames")
            if frames is None:
                self._send_json(
                    400,
                    {"error": {"code": "bad_request", "message": "missing 'frames'"}},
                )
                return
            res = srv.observation_store.put(
                session_id,
                frames=frames,
                observation_id=body.get("observation_id"),
                seq=body.get("seq"),
                state=body.get("state"),
                timestamp_s=body.get("timestamp_s"),
                max_side=body.get("max_side"),
            )
            self._send_envelope(200, res)
            return

        if path.startswith("/v1/ruainfer/sessions/") and path.endswith("/abort"):
            sid = urllib.parse.unquote(
                path[len("/v1/ruainfer/sessions/") : -len("/abort")].strip("/")
            )
            res = srv.handle_session_abort(
                session_id=sid,
                role=body.get("role"),
                request_id=body.get("request_id"),
                supersede_group=body.get("supersede_group"),
                reason=str(body.get("reason") or "client_abort"),
            )
            self._send_envelope(200, res)
            return

        if path.startswith("/v1/ruainfer/sessions/") and path.endswith("/evict"):
            sid = urllib.parse.unquote(
                path[len("/v1/ruainfer/sessions/") : -len("/evict")].strip("/")
            )
            turn = body.get("turn")
            mode = str(body.get("mode", "whole_round"))
            keep_latest = int(body.get("keep_latest", 0))
            res = srv.handle_session_evict(
                session_id=sid,
                episode_id=str(body.get("episode_id") or sid),
                turn=turn,
                mode=mode,
                keep_latest=keep_latest,
            )
            self._send_envelope(200, res)
            return

        if path == "/v1/ruainfer/evict":
            episode_id = body.get("episode_id")
            sid = body.get("session_id") or episode_id
            turn = body.get("turn")
            mode = str(body.get("mode", "whole_round"))
            res = srv.handle_session_evict(
                session_id=str(sid) if sid else None,
                episode_id=str(episode_id) if episode_id else None,
                turn=turn,
                mode=mode,
                keep_latest=int(body.get("keep_latest", 0)),
            )
            self._send_json(200, res)
            return

        if path == "/v1/admin/shutdown":
            res = srv.handle_admin_shutdown(body)
            self._send_json(200, res)
            return

        self._send_json(
            404,
            {"error": {"code": "not_found", "message": f"unknown path {path!r}"}},
        )


class _ManifestThreadingServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], owner: ManifestHttpServer) -> None:
        self.owner = owner
        super().__init__(addr, _ManifestRequestHandler)


class ManifestHttpServer:
    """Lightweight HTTP server publishing ``StackManifest`` at ``/v1/ruainfer/manifest``."""

    def __init__(
        self,
        manifest: StackManifest,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        metrics: RequestMetrics | None = None,
        eviction: EvictionCoordinator | None = None,
        observation_store: ObservationStore | None = None,
        session_control: SessionControlManager | None = None,
        role_gateways: Mapping[str, Any] | None = None,
        on_shutdown: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
        auto_stop_on_shutdown: bool = True,
    ) -> None:
        self.manifest = manifest
        self.manifest.extra.setdefault(
            "capabilities",
            [
                "media_ingress",
                "observation_store",
                "session_control",
                "request_abort",
                "stale_drop",
                "kv_eviction",
            ],
        )
        self.manifest.extra.setdefault(
            "control_plane",
            {
                "observations_path": "/v1/ruainfer/observations",
                "sessions_path": "/v1/ruainfer/sessions",
                "admin_shutdown_path": "/v1/admin/shutdown",
            },
        )
        self.host = host
        self.port = int(port)
        self.metrics = metrics or RequestMetrics()
        self.eviction = eviction or EvictionCoordinator()
        self.observation_store = observation_store or ObservationStore()
        self.session_control = session_control or SessionControlManager()
        self.role_gateways: dict[str, Any] = dict(role_gateways or {})
        self.on_shutdown = on_shutdown
        self.auto_stop_on_shutdown = auto_stop_on_shutdown
        self.shm_reader = ShmReaderCache()
        self._httpd: _ManifestThreadingServer | None = None
        self._thread: threading.Thread | None = None
        self._shutdown_requested = False

    def handle_admin_shutdown(
        self, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Trigger clean stack shutdown via ``POST /v1/admin/shutdown``."""
        req = dict(payload or {})
        result: dict[str, Any] = {
            "ok": True,
            "shutting_down": True,
            "stack": self.manifest.stack,
        }
        if self._shutdown_requested:
            return result
        self._shutdown_requested = True
        if self.on_shutdown is not None:
            extra = self.on_shutdown(req)
            if isinstance(extra, Mapping):
                result.update(extra)
        if self.auto_stop_on_shutdown:

            def _stop_async() -> None:
                time.sleep(0.05)
                self.stop()

            threading.Thread(
                target=_stop_async,
                name="ruainfer-admin-shutdown",
                daemon=True,
            ).start()
        return result

    def handle_session_abort(
        self,
        *,
        session_id: str,
        role: str | None = None,
        request_id: str | None = None,
        supersede_group: str | None = None,
        reason: str = "client_abort",
    ) -> dict[str, Any]:
        """Abort local tracking and fan out abort signals to HTTP/gateway roles."""
        local_res = self.session_control.abort(
            session_id=session_id,
            role=role,
            request_id=request_id,
            supersede_group=supersede_group,
            reason=reason,
        )
        remote_results: dict[str, Any] = {}
        target_roles = [parse_role(role)] if role else list(OPENAI_HTTP_ROLES)
        for role_enum in target_roles:
            gw = self.role_gateways.get(role_enum.value)
            if gw is not None and hasattr(gw, "handle_abort"):
                _, gw_res = gw.handle_abort(
                    {
                        "role": role_enum.value,
                        "request_id": request_id,
                        "supersede_group": supersede_group,
                        "reason": reason,
                    },
                    session_id=session_id,
                )
                remote_results[role_enum.value] = gw_res
                continue
            endpoint = self.manifest.get_role(role_enum)
            if endpoint is not None and role_enum in OPENAI_HTTP_ROLES:
                base = endpoint.url.rstrip("/")
                if base.endswith("/v1"):
                    base = base[:-3]
                abort_url = f"{base}/v1/ruainfer/sessions/{urllib.parse.quote(session_id, safe='')}/abort"
                try:
                    with httpx.Client(timeout=1.5, trust_env=False) as client:
                        resp = client.post(
                            abort_url,
                            json={
                                "role": role_enum.value,
                                "request_id": request_id,
                                "supersede_group": supersede_group,
                                "reason": reason,
                            },
                        )
                        remote_results[role_enum.value] = (
                            resp.json()
                            if resp.headers.get("content-type", "").startswith(
                                "application/json"
                            )
                            else {"status_code": resp.status_code}
                        )
                except Exception as exc:
                    remote_results[role_enum.value] = {"ok": False, "error": str(exc)}
        return {"ok": True, "local": local_res, "roles": remote_results}

    def handle_session_evict(
        self,
        *,
        session_id: str | None = None,
        episode_id: str | None = None,
        turn: Any = None,
        mode: str = "whole_round",
        keep_latest: int = 0,
    ) -> dict[str, Any]:
        """Evict role KV caches plus session observation frames and state."""
        results: dict[str, Any] = {}
        ep = episode_id or session_id
        for role_enum in OPENAI_HTTP_ROLES:
            endpoint = self.manifest.get_role(role_enum)
            if endpoint is not None:
                results[role_enum.value] = self.eviction.evict_endpoint(
                    role_enum.value,
                    endpoint.url,
                    episode_id=ep,
                    turn=turn,
                    mode=mode,
                )
        obs_evicted = (
            self.observation_store.evict_session(session_id, keep_latest=keep_latest)
            if session_id
            else 0
        )
        ctrl_cleared = (
            self.session_control.clear_session(session_id)
            if session_id and keep_latest == 0
            else {}
        )
        return {
            "ok": True,
            "results": results,
            "observation_evicted": obs_evicted,
            "session_control": ctrl_cleared,
        }

    @property
    def url(self) -> str:
        """Return the bound base URL for discovery."""
        if self._httpd is not None:
            bound_host, bound_port = self._httpd.server_address[:2]
            return f"http://{bound_host}:{bound_port}"
        return f"http://{self.host}:{self.port}"

    @property
    def manifest_url(self) -> str:
        """Return the full ``GET /v1/ruainfer/manifest`` URL."""
        return f"{self.url}{MANIFEST_PATH}"

    def start(self) -> ManifestHttpServer:
        """Start serving the discovery manifest in a background daemon thread."""
        if self._httpd is not None:
            return self
        self._httpd = _ManifestThreadingServer((self.host, self.port), self)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="ruainfer-manifest-http",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop the manifest HTTP server."""
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        self.shm_reader.close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> ManifestHttpServer:
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()


def _filter_config_roles(
    config: RUAInferConfig,
    roles: Sequence[str] | None,
    *,
    stack_name: str | None = None,
) -> RUAInferConfig:
    if not roles and not stack_name:
        return config
    update: dict[str, Any] = {}
    if stack_name:
        update["name"] = stack_name
    if roles is not None:
        role_set = [r.strip() for r in roles if r.strip()]
        unknown = [r for r in role_set if r not in config.roles]
        if unknown:
            raise ConfigError(
                f"requested roles {unknown} not defined in config; "
                f"available: {sorted(config.roles)}"
            )
        filtered_roles = {r: config.roles[r] for r in role_set}
        used_endpoints = {b.endpoint for b in filtered_roles.values()}
        filtered_endpoints = {
            ep_name: ep
            for ep_name, ep in config.endpoints.items()
            if ep_name in used_endpoints
        }
        update["roles"] = filtered_roles
        update["endpoints"] = filtered_endpoints
    return config.model_copy(update=update)


def manifest_from_deployment_plan(plan: DeploymentPlan) -> StackManifest:
    """Build a ``StackManifest`` from a resolved ``DeploymentPlan``."""
    roles: dict[str, RoleEndpoint] = {}
    for role_name, binding in plan.roles.items():
        if binding.api == "openai":
            protocol = RoleProtocol.OPENAI_HTTP.value
            url = f"{binding.base_url.rstrip('/')}/v1"
        else:
            protocol = RoleProtocol.ROLE_RPC.value
            url = binding.base_url
        extra: dict[str, Any] = {}
        if binding.adapter:
            extra["adapter"] = binding.adapter
        if binding.overrides:
            extra["overrides"] = dict(binding.overrides)
        roles[role_name] = RoleEndpoint(
            url=url,
            protocol=protocol,
            model_id=binding.model,
            capabilities=tuple(binding.capabilities),
            endpoint_id=binding.endpoint,
            api=binding.api,
            extra=extra,
        )
    return StackManifest(
        stack=plan.stack_name,
        hardware="v3",
        roles=roles,
        extra={
            "endpoints": sorted(plan.endpoints),
            "mps_enabled": bool(plan.mps and plan.mps.enabled),
        },
    )


class StackLauncher:
    """Orchestrate MPS, endpoint subprocesses, supervision, and manifest publication."""

    def __init__(
        self,
        config: RUAInferConfig,
        *,
        stack_name: str | None = None,
        roles: Iterable[str] | None = None,
        config_path: str | Path | None = None,
        python_executable: str | None = None,
        host: str | None = None,
        port: int | None = None,
        output_dir: str | Path | None = None,
        state_dir: str | Path | None = None,
        persist_state: bool = True,
        run_preflight: bool = True,
        probe: RuntimeProbe | None = None,
        on_shutdown: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
        auto_stop_on_shutdown: bool = True,
    ) -> None:
        role_list = list(roles) if roles is not None else None
        self.config = _filter_config_roles(config, role_list, stack_name=stack_name)
        self.stack_name = stack_name or self.config.name
        self.roles = role_list
        self.config_path = Path(config_path) if config_path is not None else None
        self.python_executable = python_executable
        self.host_override = host
        self.port_override = port
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.state_dir = Path(state_dir) if state_dir is not None else None
        self.persist_state = persist_state
        self.run_preflight = run_preflight
        self.probe = probe
        self.on_shutdown = on_shutdown
        self.auto_stop_on_shutdown = auto_stop_on_shutdown
        self.metrics = RequestMetrics(output_dir=self.output_dir)
        self.eviction = EvictionCoordinator()
        self.observation_store = ObservationStore()
        self.session_control = SessionControlManager()
        self.supervisor = ProcessSupervisor(use_short_ipc=True)
        self.mps = CudaMpsManager(None)
        self._manifest_server: ManifestHttpServer | None = None
        self._manifest: StackManifest | None = None
        self._plan: DeploymentPlan | None = None
        self._state_path: Path | None = None
        self._stop_lock = threading.Lock()

    @property
    def manifest(self) -> StackManifest:
        """Return the resolved ``StackManifest``."""
        if self._manifest is None:
            plan = self.build_deployment_plan(run_preflight=False)
            self._manifest = manifest_from_deployment_plan(plan)
        return self._manifest

    @property
    def manifest_server(self) -> ManifestHttpServer | None:
        """Return the active ``ManifestHttpServer`` if started."""
        return self._manifest_server

    @property
    def state_path(self) -> Path | None:
        """Return path to the persisted runtime state file, if written."""
        return self._state_path

    def build_deployment_plan(
        self, *, run_preflight: bool | None = None
    ) -> DeploymentPlan:
        """Resolve a pure ``DeploymentPlan`` from this launcher's v3 config."""
        do_preflight = (
            self.run_preflight if run_preflight is None else bool(run_preflight)
        )
        plan_port = (
            self.port_override
            if self.port_override is not None and self.port_override > 0
            else None
        )
        plan = build_deployment_plan(
            self.config,
            log_dir=self.output_dir,
            host=self.host_override,
            port=plan_port,
            config_path=self.config_path,
            default_python=self.python_executable,
            run_preflight=do_preflight,
            probe=self.probe,
        )
        self._plan = plan
        self._manifest = manifest_from_deployment_plan(plan)
        return plan

    def build_plan(self, *, run_preflight: bool | None = None) -> dict[str, Any]:
        """Return serialized ``DeploymentPlan``, ``StackManifest``, and MPS dry-run info."""
        plan = self.build_deployment_plan(run_preflight=run_preflight)
        mps_mgr = self._mps_manager_for_plan(plan)
        payload = plan.to_dict()
        payload["manifest"] = self.manifest.to_dict()
        payload["mps_dry_run"] = mps_mgr.start(dry_run=True)
        return payload

    def _mps_manager_for_plan(self, plan: DeploymentPlan) -> CudaMpsManager:
        gpu_ids = sorted(
            {
                gpu
                for ep_name in (plan.mps.endpoints if plan.mps else {})
                for gpu in plan.endpoints[ep_name].gpus
            }
        )
        visible = ",".join(str(g) for g in gpu_ids) if gpu_ids else "0"
        return CudaMpsManager.from_plan(plan.mps, cuda_visible_devices=visible)

    def start_manifest_only(
        self,
        *,
        on_shutdown: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
        auto_stop_on_shutdown: bool = True,
    ) -> ManifestHttpServer:
        """Start only the discovery manifest HTTP server."""
        if self._manifest_server is not None:
            return self._manifest_server
        plan = self.build_deployment_plan(run_preflight=False)
        manifest = manifest_from_deployment_plan(plan)
        self._manifest = manifest
        gw_host = self.host_override or plan.gateway.host
        gw_port = (
            self.port_override if self.port_override is not None else plan.gateway.port
        )
        self._manifest_server = ManifestHttpServer(
            manifest,
            host=gw_host,
            port=gw_port,
            metrics=self.metrics,
            eviction=self.eviction,
            observation_store=self.observation_store,
            session_control=self.session_control,
            on_shutdown=on_shutdown,
            auto_stop_on_shutdown=auto_stop_on_shutdown,
        ).start()
        return self._manifest_server

    def _build_runtime_state(self, plan: DeploymentPlan) -> StackRuntimeState:
        assert self._manifest_server is not None
        gw_pid = os.getpid()
        gw_ident = process_identity(gw_pid) or {}
        gw_markers = (
            [Path(sys.argv[0]).name]
            if sys.argv and sys.argv[0] and Path(sys.argv[0]).name
            else []
        )
        endpoints: list[EndpointProcessState] = []
        for proc in self.supervisor.processes:
            ident = proc.identity or {}
            pid = int(ident.get("pid") or proc.pid or 0)
            pgid = int(ident.get("pgid") or proc.pgid or pid)
            markers = list(ident.get("cmdline_markers") or proc.spec.cmdline_markers)
            ep_spec = plan.endpoints.get(proc.spec.name)
            endpoints.append(
                EndpointProcessState(
                    name=proc.spec.name,
                    pid=pid,
                    pgid=pgid,
                    start_ticks=str(ident.get("start_ticks", "")),
                    cmdline_markers=markers,
                    port=proc.spec.port,
                    url=ep_spec.base_url if ep_spec is not None else None,
                    healthcheck_url=proc.spec.healthcheck_url or None,
                    log_path=proc.spec.log_path,
                    match_token=proc.spec.match_token,
                )
            )
        mps_meta = (
            {
                "enabled": True,
                "pipe_directory": str(self.mps.pipe_dir),
                "log_directory": str(self.mps.log_dir),
                "cuda_visible_devices": self.mps.cuda_visible_devices,
            }
            if plan.mps is not None and plan.mps.enabled
            else {"enabled": False}
        )
        return StackRuntimeState(
            name=self.stack_name,
            gateway_url=self._manifest_server.url,
            gateway_pid=gw_pid,
            gateway_pgid=int(gw_ident.get("pgid") or os.getpgrp()),
            gateway_start_ticks=str(gw_ident.get("start_ticks", "")),
            gateway_cmdline_markers=gw_markers,
            endpoints=endpoints,
            log_dir=(
                str(self.output_dir) if self.output_dir is not None else plan.log_dir
            ),
            mps=mps_meta,
            shm={"root": "/dev/shm/ruainfer/media"},
            config_path=str(self.config_path) if self.config_path is not None else None,
        )

    def start(
        self, *, wait_ready: bool = True, timeout_s: float = 180.0
    ) -> StackManifest:
        """Run preflights, start MPS, spawn endpoint process groups, and publish manifest."""
        plan = self.build_deployment_plan()
        self.mps = self._mps_manager_for_plan(plan)
        if plan.mps is not None and plan.mps.enabled:
            self.mps.start(dry_run=False)

        for ep_name, ep_spec in plan.endpoints.items():
            Path(ep_spec.log_file).parent.mkdir(parents=True, exist_ok=True)
            cmd = list(ep_spec.argv)
            if ep_spec.backend == "role_worker" and "--parent-watch" not in cmd:
                cmd.append("--parent-watch")
            self.supervisor.add(
                ProcessSpec(
                    name=ep_name,
                    command=cmd,
                    env=dict(ep_spec.env),
                    healthcheck_url=ep_spec.healthcheck_url,
                    log_path=ep_spec.log_file,
                    match_token=None,
                    port=ep_spec.port,
                    cmdline_markers=list(ep_spec.cmdline_markers),
                )
            )

        manifest_srv = self.start_manifest_only(
            on_shutdown=self.on_shutdown,
            auto_stop_on_shutdown=self.auto_stop_on_shutdown,
        )
        try:
            self.supervisor.start_all(wait_ready=wait_ready, timeout_s=timeout_s)
            if self.persist_state:
                self._state_path = write_stack_state(
                    self._build_runtime_state(plan),
                    state_dir=self.state_dir,
                )
        except Exception:
            self.stop()
            raise
        return manifest_srv.manifest

    def stop(self) -> None:
        """Stop all supervised endpoint process groups, gateway, MPS, and state file."""
        with self._stop_lock:
            if self._manifest_server is not None:
                self._manifest_server.stop()
                self._manifest_server = None
            self.supervisor.stop_all()
            self.mps.stop()
            self.metrics.close()
            if self.persist_state:
                remove_stack_state(
                    self.stack_name,
                    state_dir=self.state_dir,
                    path=self._state_path,
                )
            self._state_path = None

    def __enter__(self) -> StackLauncher:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


def _launch_detached(
    resolved_name: str,
    *,
    config_path: Path,
    name: str | None,
    host: str | None,
    port: int | None,
    roles: list[str] | None,
    log_dir: str | Path | None,
    timeout_s: float,
    state_dir: str | Path | None,
) -> int:
    resolved_log_dir = get_log_dir(resolved_name, log_dir)
    resolved_log_dir.mkdir(parents=True, exist_ok=True)
    gateway_log = resolved_log_dir / "gateway.log"
    cmd = [
        sys.executable,
        "-m",
        "ruainfer.orchestrator.launcher",
        "--config",
        str(config_path),
        "--log-dir",
        str(resolved_log_dir),
        "--timeout",
        str(timeout_s),
    ]
    if name is not None:
        cmd.extend(["--name", name])
    if host is not None:
        cmd.extend(["--host", host])
    if port is not None:
        cmd.extend(["--port", str(port)])
    if roles:
        cmd.extend(["--roles", ",".join(roles)])
    if state_dir is not None:
        cmd.extend(["--state-dir", str(state_dir)])

    with open(gateway_log, "ab") as log_handle:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        exit_code = proc.poll()
        if exit_code is not None:
            print(
                f"error: detached stack {resolved_name!r} exited early with code "
                f"{exit_code}; check {gateway_log}",
                file=sys.stderr,
            )
            return int(exit_code) or 1
        state = load_stack_state(resolved_name, state_dir=state_dir)
        if state is not None and state.gateway_url:
            try:
                with httpx.Client(timeout=2.0, trust_env=False) as client:
                    resp = client.get(f"{state.gateway_url.rstrip('/')}/health")
                    if 200 <= resp.status_code < 300:
                        print(
                            f"RUAInfer stack {resolved_name!r} detached at "
                            f"{state.gateway_url} (logs: {resolved_log_dir})",
                            flush=True,
                        )
                        return 0
            except httpx.HTTPError:
                pass
        time.sleep(0.2)

    print(
        f"error: detached stack {resolved_name!r} did not become healthy within "
        f"{timeout_s:.1f}s; check {gateway_log}",
        file=sys.stderr,
    )
    return 1


def launch_stack(
    cfg: RUAInferConfig,
    *,
    config_path: str | Path | None = None,
    name: str | None = None,
    host: str | None = None,
    port: int | None = None,
    roles: list[str] | None = None,
    log_dir: str | Path | None = None,
    timeout_s: float = 120.0,
    detach: bool = False,
    dry_run: bool = False,
    run_preflight: bool | None = None,
    wait_ready: bool = True,
    state_dir: str | Path | None = None,
) -> int:
    """Launch or dry-run a RUAInfer v3 stack from a validated ``RUAInferConfig``."""
    resolved_name = name or cfg.name
    effective_preflight = (
        (not dry_run) if run_preflight is None else bool(run_preflight)
    )
    resolved_log_dir = get_log_dir(resolved_name, log_dir) if not dry_run else log_dir

    launcher = StackLauncher(
        cfg,
        stack_name=resolved_name,
        roles=roles,
        config_path=config_path,
        host=host,
        port=port,
        output_dir=resolved_log_dir,
        state_dir=state_dir,
        run_preflight=effective_preflight,
    )
    if dry_run:
        plan_dict = launcher.build_plan(run_preflight=effective_preflight)
        print(json.dumps(plan_dict, indent=2))
        return 0

    if detach:
        if config_path is None:
            raise ConfigError("detached launch requires --config <yaml>")
        launcher.build_deployment_plan(run_preflight=effective_preflight)
        return _launch_detached(
            resolved_name,
            config_path=Path(config_path),
            name=name,
            host=host,
            port=port,
            roles=roles,
            log_dir=resolved_log_dir,
            timeout_s=timeout_s,
            state_dir=state_dir,
        )

    stop_event = threading.Event()

    def _handle_signal(*_: Any) -> None:
        stop_event.set()

    def _on_admin_shutdown(_: dict[str, Any]) -> dict[str, Any]:
        stop_event.set()
        return {"ok": True}

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    launcher.on_shutdown = _on_admin_shutdown
    launcher.auto_stop_on_shutdown = False
    with launcher:
        launcher.start(wait_ready=wait_ready, timeout_s=timeout_s)
        assert launcher.manifest_server is not None
        print(
            f"RUAInfer stack {resolved_name!r} serving manifest at "
            f"{launcher.manifest_server.manifest_url}",
            flush=True,
        )
        while not stop_event.is_set():
            stop_event.wait(timeout=0.5)
    return 0


def serve_from_args(args: argparse.Namespace) -> int:
    """Entrypoint invoked by ``ruainfer.cli.serve``."""
    config_path = getattr(args, "config", None)
    if config_path is None:
        raise ConfigError("-c / --config <yaml> is required")
    cfg = load_config(config_path)
    roles = (
        [r.strip() for r in args.roles.split(",") if r.strip()]
        if getattr(args, "roles", None)
        else None
    )
    dry_run = bool(getattr(args, "dry_run", False))
    preflight_flag = bool(getattr(args, "preflight", False))
    run_preflight = True if preflight_flag else (not dry_run)
    return launch_stack(
        cfg,
        config_path=config_path,
        name=getattr(args, "name", None),
        host=getattr(args, "host", None),
        port=getattr(args, "port", None),
        roles=roles,
        log_dir=getattr(args, "log_dir", None),
        timeout_s=float(getattr(args, "timeout", 120.0)),
        detach=bool(getattr(args, "detach", False)),
        dry_run=dry_run,
        run_preflight=run_preflight,
        state_dir=getattr(args, "state_dir", None),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ruainfer-launcher",
        description="Launch a RUAInfer v3 stack from a strict YAML config.",
    )
    parser.add_argument("--config", "-c", type=Path, required=True)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--roles", type=str, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--state-dir", type=Path, default=None)
    parser.add_argument("--detach", "-d", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m ruainfer.orchestrator.launcher``."""
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    return serve_from_args(args)


if __name__ == "__main__":
    sys.exit(main())
