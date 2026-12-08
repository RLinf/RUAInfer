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

"""Unit tests for ``ruainfer.hardware`` profiles and GPU detection."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest

from ruainfer.core.errors import HardwareError
from ruainfer.hardware import (
    GpuDeviceInfo,
    detect_gpus,
    detect_hardware_environment,
    get_hardware_profile,
    infer_profile_name,
    list_hardware_profiles,
)


def test_static_hardware_profiles() -> None:
    names = [p.name for p in list_hardware_profiles()]
    assert set(names) == {"a800", "b300", "domestic", "h100", "mi325x", "rtx4090"}

    a800 = get_hardware_profile("a800")
    assert a800.max_gpus == 8
    assert a800.sm_version == "8.0"
    assert a800.default_precision == "bf16"
    assert a800.mps_default_enabled is False

    h100 = get_hardware_profile("h100")
    assert h100.max_gpus == 8
    assert h100.supports_fp8 is True
    assert h100.supports_fa3 is True

    b300 = get_hardware_profile("b300")
    assert b300.max_gpus == 1
    assert b300.vram_gb == 275
    assert b300.supports_nvfp4 is True
    assert b300.mps_default_enabled is True

    assert get_hardware_profile("rtx4090").status == "tbd"
    assert get_hardware_profile("domestic").status == "tbd"

    with pytest.raises(HardwareError):
        get_hardware_profile("unknown_gpu")


def test_detect_gpus_from_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "shutil.which",
        lambda cmd: "/usr/bin/nvidia-smi" if cmd == "nvidia-smi" else None,
    )

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout="0, NVIDIA B300, 281600, 10.3, GPU-1234\n",
            stderr="",
        )

    monkeypatch.setattr("subprocess.run", fake_run)
    gpus = detect_gpus()
    assert len(gpus) == 1
    assert gpus[0] == GpuDeviceInfo(
        index=0,
        name="NVIDIA B300",
        memory_total_mb=281600,
        compute_capability="10.3",
        uuid="GPU-1234",
    )
    assert infer_profile_name(gpus) == "b300"


def test_detect_gpus_from_rocm_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    props = SimpleNamespace(
        name="AMD Radeon Graphics",
        total_memory=261824 * 1024 * 1024,
        major=9,
        minor=4,
        gcnArchName="gfx942:sramecc+:xnack-",
    )
    fake_torch = SimpleNamespace(
        version=SimpleNamespace(hip="7.1"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_properties=lambda idx: props,
        ),
    )
    monkeypatch.setattr("shutil.which", lambda _: None)
    monkeypatch.setattr("ruainfer.hardware.detect.find_spec", lambda _: object())
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    gpus = detect_gpus()
    assert gpus[0].compute_capability == "gfx942"
    assert infer_profile_name(gpus) == "mi325x"

    mi300x = GpuDeviceInfo(
        index=0, name=props.name, memory_total_mb=196608, compute_capability="gfx942"
    )
    assert infer_profile_name([mi300x]) is None


def test_detect_gpus_cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _: None)
    monkeypatch.setattr("ruainfer.hardware.detect.find_spec", lambda _: None)
    env = detect_hardware_environment()
    assert env.gpus == []
    assert env.detected_profile is None
    assert env.mps_available is False
    assert env.torch_cuda_available is False
