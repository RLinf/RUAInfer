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

"""Process supervisor with short IPC ``TMPDIR``, parent-watch, and ownership checks."""

from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("ruainfer.supervisor")

UNIX_SOCKET_MAX_PATH_BYTES = 108


def create_short_ipc_dir(
    *,
    prefix: str = "ruainfer-",
    base_dir: str | Path = "/tmp",
) -> tempfile.TemporaryDirectory[str]:
    """Create a short temporary directory so Unix IPC sockets stay under 108 bytes.

    PyTorch symmetric-memory and vLLM IPC channels append socket suffixes to
    ``TMPDIR`` and ``VLLM_RPC_BASE_PATH``, failing on long shared-disk paths.
    """
    base = Path(base_dir)
    if not base.is_dir():
        base = Path(tempfile.gettempdir())
    return tempfile.TemporaryDirectory(prefix=prefix, dir=str(base))


def apply_short_ipc_env(
    env: Mapping[str, str],
    ipc_dir: str | Path,
) -> dict[str, str]:
    """Return a copy of ``env`` with short ``TMPDIR`` and ``VLLM_RPC_BASE_PATH``."""
    out = dict(env)
    ipc_str = str(ipc_dir)
    out["TMPDIR"] = ipc_str
    out["VLLM_RPC_BASE_PATH"] = ipc_str
    return out


def watch_parent_death(on_death: Callable[[], None]) -> threading.Thread:
    """Invoke ``on_death()`` from a daemon thread when ``stdin`` reaches EOF."""

    def _watch() -> None:
        try:
            fd = sys.stdin.fileno()
            while os.read(fd, 4096):
                pass
        except Exception:
            pass
        on_death()

    thread = threading.Thread(target=_watch, name="ruainfer-parent-watch", daemon=True)
    thread.start()
    return thread


def pick_free_port(host: str = "127.0.0.1") -> int:
    """Return an ephemeral unused TCP port on ``host``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def check_port_free(host: str, port: int) -> None:
    """Raise ``RuntimeError`` if ``host:port`` is already bound."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError as exc:
            raise RuntimeError(
                f"Port {host}:{port} is already in use; refusing to collide"
            ) from exc


def process_identity(pid: int) -> dict[str, Any] | None:
    """Read ``(pid, start_ticks, cmdline)`` from ``/proc/<pid>`` on Linux."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        cmdline = (
            Path(f"/proc/{pid}/cmdline")
            .read_bytes()
            .replace(b"\0", b" ")
            .decode(errors="replace")
        )
        return {"pid": int(pid), "start_ticks": stat[19], "cmdline": cmdline}
    except (FileNotFoundError, ProcessLookupError, IndexError, OSError):
        return None


def is_owned_process(entry: Mapping[str, Any]) -> bool:
    """Verify a PID still matches its recorded ``start_ticks`` and command markers."""
    pid = int(entry["pid"])
    actual = process_identity(pid)
    if actual is None:
        return False
    if actual["start_ticks"] != entry.get("start_ticks"):
        return False
    match_token = entry.get("match_token")
    if match_token and str(match_token) not in actual["cmdline"]:
        return False
    port = entry.get("port")
    if port is not None and f"--port {port}" not in actual["cmdline"]:
        return False
    return True


def stop_owned_processes(
    entries: list[Mapping[str, Any]],
    *,
    timeout_s: float = 15.0,
) -> dict[str, list[int]]:
    """Gracefully terminate only verified owned processes (never unowned PIDs)."""
    stopped: list[Mapping[str, Any]] = []
    refused: list[int] = []
    for entry in reversed(entries):
        if not is_owned_process(entry):
            refused.append(int(entry["pid"]))
            continue
        pid = int(entry["pid"])
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        except PermissionError:
            os.kill(pid, signal.SIGTERM)
        stopped.append(entry)

    deadline = time.monotonic() + timeout_s
    while any(is_owned_process(e) for e in stopped) and time.monotonic() < deadline:
        time.sleep(0.2)

    for entry in stopped:
        if is_owned_process(entry):
            pid = int(entry["pid"])
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                os.kill(pid, signal.SIGKILL)

    return {
        "stopped_owned_pids": [int(e["pid"]) for e in stopped],
        "absent_or_identity_mismatch_pids": refused,
    }


@dataclass
class ProcessSpec:
    """Launch description for a single supervised service process."""

    name: str
    command: list[str]
    env: dict[str, str]
    healthcheck_url: str = ""
    log_path: str | None = None
    cwd: str | None = None
    match_token: str | None = None
    port: int | None = None


class SupervisedProcess:
    """Manage a single child process with short IPC TMPDIR and parent-watch pipe."""

    def __init__(self, spec: ProcessSpec, *, use_short_ipc: bool = True) -> None:
        self.spec = spec
        self.use_short_ipc = use_short_ipc
        self._ipc_dir: tempfile.TemporaryDirectory[str] | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_file: Any = None
        self._identity: dict[str, Any] | None = None

    @property
    def pid(self) -> int | None:
        """Return child PID if started."""
        return self._proc.pid if self._proc is not None else None

    @property
    def identity(self) -> dict[str, Any] | None:
        """Return recorded ownership metadata for the spawned process."""
        return dict(self._identity) if self._identity is not None else None

    def poll(self) -> int | None:
        """Return exit code if exited, or ``None`` if running or unstarted."""
        return self._proc.poll() if self._proc is not None else None

    def start(self) -> None:
        """Spawn the supervised child process."""
        if self._proc is not None and self._proc.poll() is None:
            return
        env = dict(self.spec.env)
        if self.use_short_ipc:
            self._ipc_dir = create_short_ipc_dir(prefix=f"rua-{self.spec.name}-")
            env = apply_short_ipc_env(env, self._ipc_dir.name)
        self._log_file = (
            open(self.spec.log_path, "ab")
            if self.spec.log_path
            else open(os.devnull, "wb")
        )
        self._proc = subprocess.Popen(
            self.spec.command,
            stdin=subprocess.PIPE,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=self.spec.cwd,
            start_new_session=True,
        )
        ident = process_identity(self._proc.pid) or {"pid": self._proc.pid}
        if self.spec.match_token:
            ident["match_token"] = self.spec.match_token
        if self.spec.port is not None:
            ident["port"] = self.spec.port
        self._identity = ident
        logger.info("Started %s (pid=%s)", self.spec.name, self._proc.pid)

    def wait_ready(
        self,
        *,
        timeout_s: float = 120.0,
        poll_interval_s: float = 0.25,
    ) -> bool:
        """Poll ``spec.healthcheck_url`` until healthy or child crashes."""
        if not self.spec.healthcheck_url:
            return self.poll() is None
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            exit_code = self.poll()
            if exit_code is not None:
                raise RuntimeError(
                    f"service {self.spec.name!r} exited early with code {exit_code}"
                )
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                req = urllib.request.Request(self.spec.healthcheck_url, method="GET")
                with opener.open(req, timeout=2.0) as resp:
                    if 200 <= int(resp.status) < 300:
                        return True
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(poll_interval_s)
        raise TimeoutError(
            f"service {self.spec.name!r} failed readiness check within {timeout_s:.1f}s"
        )

    def stop(self, *, timeout_s: float = 15.0) -> None:
        """Close parent-watch pipe and gracefully terminate the child process."""
        proc = self._proc
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
            self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None
        if self._ipc_dir is not None:
            self._ipc_dir.cleanup()
            self._ipc_dir = None


class ProcessSupervisor:
    """Lifecycle manager for an ordered set of ``SupervisedProcess`` instances."""

    def __init__(self, *, use_short_ipc: bool = True) -> None:
        self._use_short_ipc = use_short_ipc
        self._processes: list[SupervisedProcess] = []

    @property
    def processes(self) -> list[SupervisedProcess]:
        """Return currently registered supervised processes."""
        return list(self._processes)

    def add(self, spec: ProcessSpec) -> SupervisedProcess:
        """Register a process spec with the supervisor."""
        proc = SupervisedProcess(spec, use_short_ipc=self._use_short_ipc)
        self._processes.append(proc)
        return proc

    def start_all(self, *, wait_ready: bool = True, timeout_s: float = 120.0) -> None:
        """Start all registered processes; roll back cleanly on startup failure."""
        started: list[SupervisedProcess] = []
        try:
            for proc in self._processes:
                proc.start()
                started.append(proc)
                if wait_ready:
                    proc.wait_ready(timeout_s=timeout_s)
        except Exception:
            for proc in reversed(started):
                proc.stop()
            raise

    def stop_all(self, *, timeout_s: float = 15.0) -> None:
        """Stop all supervised processes in reverse startup order."""
        for proc in reversed(self._processes):
            proc.stop(timeout_s=timeout_s)

    def __enter__(self) -> ProcessSupervisor:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop_all()
