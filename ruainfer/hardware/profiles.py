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

"""Static hardware capability profiles for RUAInfer target accelerators."""

from __future__ import annotations

from dataclasses import dataclass

from ruainfer.core.errors import HardwareError


@dataclass(frozen=True)
class HardwareProfile:
    """Static capability description for a hardware target profile."""

    name: str
    arch: str
    sm_version: str
    gpu_model: str
    vram_gb: int
    max_gpus: int
    supported_precisions: tuple[str, ...]
    default_precision: str
    supports_fp8: bool = False
    supports_nvfp4: bool = False
    supports_fa3: bool = False
    mps_default_enabled: bool = False
    status: str = "verified"
    notes: str = ""


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "a800": HardwareProfile(
        name="a800",
        arch="nvidia_ampere",
        sm_version="8.0",
        gpu_model="NVIDIA A800-SXM4-80GB",
        vram_gb=80,
        max_gpus=8,
        supported_precisions=("bf16", "fp16"),
        default_precision="bf16",
        supports_fp8=False,
        supports_nvfp4=False,
        supports_fa3=False,
        mps_default_enabled=False,
        status="verified",
        notes="8x A800-80GB SM80 BF16 profile with FlashAttention-2 and DFlash2/MTP.",
    ),
    "h100": HardwareProfile(
        name="h100",
        arch="nvidia_hopper",
        sm_version="9.0",
        gpu_model="NVIDIA H100-80GB-HBM3",
        vram_gb=80,
        max_gpus=8,
        supported_precisions=("bf16", "fp8"),
        default_precision="bf16",
        supports_fp8=True,
        supports_nvfp4=False,
        supports_fa3=True,
        mps_default_enabled=False,
        status="verified",
        notes="8x H100-80GB SM90 BF16/FP8 profile with Hopper GDN kernels and FA3.",
    ),
    "b300": HardwareProfile(
        name="b300",
        arch="nvidia_blackwell",
        sm_version="10.3a",
        gpu_model="NVIDIA B300-275GB",
        vram_gb=275,
        max_gpus=1,
        supported_precisions=("nvfp4", "fp8", "bf16"),
        default_precision="nvfp4",
        supports_fp8=True,
        supports_nvfp4=True,
        supports_fa3=False,
        mps_default_enabled=True,
        status="verified",
        notes=(
            "Single-GPU B300-275GB SM103a NVFP4/FP8 profile (max_gpus=1, "
            "co-located MPS enabled by default)."
        ),
    ),
    "mi325x": HardwareProfile(
        name="mi325x",
        arch="amd_cdna3",
        sm_version="gfx942",
        gpu_model="AMD Instinct MI325X",
        vram_gb=256,
        max_gpus=8,
        supported_precisions=("bf16", "fp8"),
        default_precision="bf16",
        supports_fp8=True,
        supports_nvfp4=False,
        supports_fa3=False,
        mps_default_enabled=False,
        status="tbd",
        notes="8x MI325X-256GB gfx942 ROCm profile using upstream vLLM AITER backends; no MPS.",
    ),
    "rtx4090": HardwareProfile(
        name="rtx4090",
        arch="nvidia_ada",
        sm_version="8.9",
        gpu_model="NVIDIA GeForce RTX 4090",
        vram_gb=24,
        max_gpus=8,
        supported_precisions=("bf16", "fp16", "fp8"),
        default_precision="bf16",
        supports_fp8=True,
        supports_nvfp4=False,
        supports_fa3=False,
        mps_default_enabled=False,
        status="tbd",
        notes="TBD profile template for RTX 4090 SM89 deployments.",
    ),
    "domestic": HardwareProfile(
        name="domestic",
        arch="domestic",
        sm_version="tbd",
        gpu_model="Domestic Accelerator (TBD)",
        vram_gb=0,
        max_gpus=8,
        supported_precisions=("bf16", "fp16"),
        default_precision="bf16",
        supports_fp8=False,
        supports_nvfp4=False,
        supports_fa3=False,
        mps_default_enabled=False,
        status="tbd",
        notes="TBD profile template for domestic AI accelerators.",
    ),
}


def get_hardware_profile(name: str) -> HardwareProfile:
    """Look up a static hardware profile by name.

    Args:
        name: Profile identifier (e.g. ``"a800"``, ``"h100"``, ``"b300"``).

    Returns:
        Matching HardwareProfile.

    Raises:
        HardwareError: If ``name`` is not a registered profile.
    """
    key = name.strip().lower()
    profile = HARDWARE_PROFILES.get(key)
    if profile is None:
        available = ", ".join(sorted(HARDWARE_PROFILES))
        raise HardwareError(
            f"unknown hardware profile {name!r}; available: {available}"
        )
    return profile


def list_hardware_profiles() -> list[HardwareProfile]:
    """Return all registered hardware profiles in deterministic order."""
    return [HARDWARE_PROFILES[key] for key in sorted(HARDWARE_PROFILES)]
