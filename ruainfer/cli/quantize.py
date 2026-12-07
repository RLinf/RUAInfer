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

"""``ruainfer quantize`` / ``ruainfer-quantize`` CLI entrypoint."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path


def add_quantize_arguments(
    parser: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Register ``quantize`` CLI options on ``parser``."""
    parser.add_argument(
        "--role",
        choices=("planner", "observer", "grounder"),
        required=True,
        help="Target model role to quantize.",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Source HuggingFace model ID or local checkpoint directory.",
    )
    parser.add_argument(
        "--method",
        choices=("nvfp4", "fp8"),
        default="nvfp4",
        help="Quantization recipe (default: nvfp4).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for the quantized checkpoint.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print quantization plan without running GPU calibration.",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build standalone parser for ``ruainfer-quantize``."""
    parser = argparse.ArgumentParser(
        prog="ruainfer-quantize",
        description="Export quantized RUAInfer checkpoints (NVFP4 / FP8).",
    )
    return add_quantize_arguments(parser)


def run_quantize(args: argparse.Namespace) -> int:
    """Delegate quantization to ``scripts.quantize`` exporter modules."""
    if args.dry_run:
        print(
            f"[dry-run] role={args.role} model={args.model} "
            f"method={args.method} output={args.output}"
        )
        return 0
    module_name = (
        "scripts.quantize.export_molmo2_nvfp4"
        if args.role == "grounder"
        else "scripts.quantize.export_qwen38_nvfp4"
    )
    try:
        exporter = import_module(module_name)
    except ImportError as exc:
        print(
            f"error: quantization module {module_name!r} is unavailable: {exc}",
            file=sys.stderr,
        )
        return 1
    if hasattr(exporter, "main"):
        return int(exporter.main(["--model", args.model, "--output", str(args.output)]))
    print(f"error: {module_name!r} exposes no main() entrypoint", file=sys.stderr)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``ruainfer-quantize``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return run_quantize(args)


if __name__ == "__main__":
    sys.exit(main())
