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

"""Hardware profile definitions and torch-optional GPU detection."""

from ruainfer.hardware.detect import (
    GpuDeviceInfo,
    HardwareEnvironment,
    detect_gpus,
    detect_hardware_environment,
    infer_profile_name,
    is_mps_available,
)
from ruainfer.hardware.profiles import (
    HARDWARE_PROFILES,
    HardwareProfile,
    get_hardware_profile,
    list_hardware_profiles,
)

__all__ = [
    "HARDWARE_PROFILES",
    "GpuDeviceInfo",
    "HardwareEnvironment",
    "HardwareProfile",
    "detect_gpus",
    "detect_hardware_environment",
    "get_hardware_profile",
    "infer_profile_name",
    "is_mps_available",
    "list_hardware_profiles",
]
