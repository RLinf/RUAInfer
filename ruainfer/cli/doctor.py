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

"""``ruainfer doctor`` / ``ruainfer-doctor`` diagnostic CLI."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Sequence
from importlib.util import find_spec
from typing import Any

from ruainfer.hardware.detect import detect_hardware_environment
from ruainfer.hardware.profiles import get_hardware_profile
from ruainfer.utils.rpc.codec import is_shm_available

_CORE_MODULES = ("httpx", "msgpack", "numpy", "yaml", "pydantic")
_OPTIONAL_MODULES = ("torch", "vllm", "sglang", "PIL")


def add_doctor_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register ``doctor`` CLI options on ``parser``."""
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit diagnostics as JSON.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Validate against a specific hardware profile name.",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build standalone parser for ``ruainfer-doctor``."""
    parser = argparse.ArgumentParser(
        prog="ruainfer-doctor",
        description="Inspect host GPU, protocol, and optional serving dependencies.",
    )
    return add_doctor_arguments(parser)


def collect_diagnostics(*, profile: str | None = None) -> dict[str, Any]:
    """Collect host environment and dependency diagnostics."""
    env = detect_hardware_environment()
    core_status = {mod: find_spec(mod) is not None for mod in _CORE_MODULES}
    optional_status = {mod: find_spec(mod) is not None for mod in _OPTIONAL_MODULES}
    target_profile = profile or env.detected_profile
    profile_info: dict[str, Any] | None = None
    profile_error: str | None = None
    if target_profile:
        try:
            prof = get_hardware_profile(target_profile)
            profile_info = {
                "name": prof.name,
                "arch": prof.arch,
                "sm_version": prof.sm_version,
                "max_gpus": prof.max_gpus,
                "default_precision": prof.default_precision,
                "mps_default_enabled": prof.mps_default_enabled,
                "status": prof.status,
            }
        except Exception as exc:
            profile_error = str(exc)

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "shm_available": is_shm_available(),
        "mps_available": env.mps_available,
        "torch_cuda_available": env.torch_cuda_available,
        "detected_profile": env.detected_profile,
        "profile": profile_info,
        "profile_error": profile_error,
        "gpus": [
            {
                "index": gpu.index,
                "name": gpu.name,
                "memory_total_mb": gpu.memory_total_mb,
                "compute_capability": gpu.compute_capability,
            }
            for gpu in env.gpus
        ],
        "core_dependencies": core_status,
        "optional_dependencies": optional_status,
    }


def run_doctor(args: argparse.Namespace) -> int:
    """Execute host diagnostics and print a report."""
    report = collect_diagnostics(profile=args.profile)
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Python: {report['python']} ({report['platform']})")
        print(f"SHM (/dev/shm): {'ok' if report['shm_available'] else 'unavailable'}")
        print(f"CUDA MPS binary: {'ok' if report['mps_available'] else 'missing'}")
        print(f"Detected profile: {report['detected_profile'] or 'cpu/unknown'}")
        if report["gpus"]:
            for gpu in report["gpus"]:
                print(
                    f"  GPU {gpu['index']}: {gpu['name']} "
                    f"({gpu['memory_total_mb']} MiB, sm={gpu['compute_capability']})"
                )
        else:
            print("  GPUs: none detected (CPU-only client mode supported)")
        if report["profile_error"]:
            print(f"Profile error: {report['profile_error']}")
        print(
            "Core deps: "
            + ", ".join(
                f"{k}={'ok' if v else 'missing'}"
                for k, v in report["core_dependencies"].items()
            )
        )
        print(
            "Optional GPU deps: "
            + ", ".join(
                f"{k}={'ok' if v else 'missing'}"
                for k, v in report["optional_dependencies"].items()
            )
        )
    missing_core = [k for k, ok in report["core_dependencies"].items() if not ok]
    return 1 if missing_core or report["profile_error"] else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``ruainfer-doctor``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return run_doctor(args)


if __name__ == "__main__":
    sys.exit(main())
