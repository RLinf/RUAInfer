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

"""Zero-dependency GPU detection with optional ``torch.cuda`` fallback."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.util import find_spec


@dataclass(frozen=True)
class GpuDeviceInfo:
    """Detected GPU device metadata."""

    index: int
    name: str
    memory_total_mb: int
    compute_capability: str | None = None
    uuid: str | None = None


@dataclass(frozen=True)
class HardwareEnvironment:
    """Summary of detected GPUs and runtime capabilities on the host."""

    gpus: list[GpuDeviceInfo]
    detected_profile: str | None
    mps_available: bool
    torch_cuda_available: bool


def _query_nvidia_smi() -> list[GpuDeviceInfo]:
    if shutil.which("nvidia-smi") is None:
        return []
    queries = (
        "index,name,memory.total,compute_cap,uuid",
        "index,name,memory.total,uuid",
    )
    for query in queries:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    f"--query-gpu={query}",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        if proc.returncode != 0 or not proc.stdout.strip():
            continue
        gpus: list[GpuDeviceInfo] = []
        has_cc = "compute_cap" in query
        for line in proc.stdout.strip().splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < (5 if has_cc else 4):
                continue
            try:
                index = int(parts[0])
                mem_mb = int(float(parts[2]))
            except ValueError:
                continue
            cc = parts[3] if has_cc else None
            uuid = parts[4] if has_cc else parts[3]
            gpus.append(
                GpuDeviceInfo(
                    index=index,
                    name=parts[1],
                    memory_total_mb=mem_mb,
                    compute_capability=cc or None,
                    uuid=uuid or None,
                )
            )
        if gpus:
            return gpus
    return []


def _query_torch_cuda() -> tuple[bool, list[GpuDeviceInfo]]:
    if find_spec("torch") is None:
        return False, []
    try:
        import torch

        if not torch.cuda.is_available():
            return False, []
        gpus: list[GpuDeviceInfo] = []
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            # ROCm reports a generic marketing name; the gfx target is the stable identifier.
            gcn_arch = getattr(props, "gcnArchName", "") if torch.version.hip else ""
            gpus.append(
                GpuDeviceInfo(
                    index=idx,
                    name=str(props.name),
                    memory_total_mb=int(props.total_memory // (1024 * 1024)),
                    compute_capability=gcn_arch.split(":")[0]
                    or f"{props.major}.{props.minor}",
                )
            )
        return True, gpus
    except Exception:
        return False, []


def detect_gpus() -> list[GpuDeviceInfo]:
    """Detect available GPUs via ``nvidia-smi`` or optional ``torch.cuda``."""
    gpus = _query_nvidia_smi()
    if gpus:
        return gpus
    _, torch_gpus = _query_torch_cuda()
    return torch_gpus


def infer_profile_name(gpus: Sequence[GpuDeviceInfo]) -> str | None:
    """Infer the closest static hardware profile name from detected GPUs."""
    if not gpus:
        return None
    joined = " ".join(gpu.name.upper() for gpu in gpus)
    if "B300" in joined:
        return "b300"
    if "H100" in joined:
        return "h100"
    if "A800" in joined:
        return "a800"
    if "4090" in joined:
        return "rtx4090"
    if "MI325" in joined or any(
        gpu.compute_capability == "gfx942" and gpu.memory_total_mb >= 250 * 1024
        for gpu in gpus
    ):
        return "mi325x"
    return None


def is_mps_available() -> bool:
    """Return True if the NVIDIA CUDA MPS control daemon binary is available."""
    return shutil.which("nvidia-cuda-mps-control") is not None


def detect_hardware_environment() -> HardwareEnvironment:
    """Collect GPU devices, inferred profile, MPS, and torch CUDA status."""
    gpus = _query_nvidia_smi()
    torch_available = False
    if find_spec("torch") is not None:
        torch_available, torch_gpus = _query_torch_cuda()
        if not gpus:
            gpus = torch_gpus
    return HardwareEnvironment(
        gpus=gpus,
        detected_profile=infer_profile_name(gpus),
        mps_available=is_mps_available(),
        torch_cuda_available=torch_available,
    )
