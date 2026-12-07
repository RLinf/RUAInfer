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

"""``ruainfer bench`` / ``ruainfer-bench`` CLI entrypoint."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path


def add_bench_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register ``bench`` CLI options on ``parser``."""
    parser.add_argument(
        "--suite",
        choices=("inference", "perception", "colocated", "e2e"),
        default="inference",
        help="Benchmark suite to execute (default: inference).",
    )
    parser.add_argument(
        "--hardware",
        type=str,
        default="auto",
        help="Hardware profile label for reporting (auto, a800, h100, b300).",
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://127.0.0.1:8080",
        help="RUAInfer gateway or role endpoint URL.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path for benchmark metrics.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=20,
        help="Number of measured benchmark iterations (default: 20).",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build standalone parser for ``ruainfer-bench``."""
    parser = argparse.ArgumentParser(
        prog="ruainfer-bench",
        description="Run RUAInfer inference and perception benchmarks.",
    )
    return add_bench_arguments(parser)


def run_bench(args: argparse.Namespace) -> int:
    """Dispatch benchmark execution to ``benchmarks.inference`` or ``benchmarks.e2e``."""
    module_name = (
        "benchmarks.e2e.runner"
        if args.suite == "e2e"
        else "benchmarks.inference.runner"
    )
    try:
        runner = import_module(module_name)
    except ImportError as exc:
        print(
            f"error: benchmark runner {module_name!r} is unavailable: {exc}",
            file=sys.stderr,
        )
        return 1

    if hasattr(runner, "run_from_args"):
        return int(runner.run_from_args(args))
    if hasattr(runner, "main"):
        cli_args = [
            "--url",
            args.url,
            "--hardware",
            args.hardware,
            "--iterations",
            str(args.iterations),
        ]
        if args.suite != "e2e":
            cli_args.extend(["--suite", args.suite])
        if args.output is not None:
            cli_args.extend(["--output", str(args.output)])
        return int(runner.main(cli_args))

    print(
        f"error: {module_name!r} has no run_from_args or main entrypoint",
        file=sys.stderr,
    )
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``ruainfer-bench``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return run_bench(args)


if __name__ == "__main__":
    sys.exit(main())
