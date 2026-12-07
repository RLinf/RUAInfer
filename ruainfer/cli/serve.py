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

"""``ruainfer serve`` / ``ruainfer-serve`` CLI entrypoint."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path

from ruainfer.core.config import StackConfig, load_stack_config
from ruainfer.core.errors import RUAInferError


def add_serve_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register ``serve`` CLI options on ``parser``."""
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to stack YAML config (e.g. configs/stacks/lento/b300_1gpu.yaml).",
    )
    parser.add_argument(
        "--stack",
        type=str,
        default="lento",
        help="Registered stack name when --config is omitted (default: lento).",
    )
    parser.add_argument(
        "--hardware",
        type=str,
        default="auto",
        help="Target hardware profile (auto, a800, h100, b300, rtx4090, domestic).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Override gateway bind host.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Override gateway bind port.",
    )
    parser.add_argument(
        "--roles",
        type=str,
        default=None,
        help="Comma-separated subset of roles to launch (e.g. planner,grounder).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved launch commands and exit without spawning processes.",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build standalone parser for ``ruainfer-serve``."""
    parser = argparse.ArgumentParser(
        prog="ruainfer-serve",
        description="Launch a RUAInfer multi-role inference stack.",
    )
    return add_serve_arguments(parser)


def _resolve_stack_config(args: argparse.Namespace) -> StackConfig | None:
    if args.config is not None:
        cfg = load_stack_config(args.config)
    else:
        default_dir = Path("configs") / "stacks" / args.stack
        if args.hardware != "auto" and default_dir.is_dir():
            matches = sorted(default_dir.glob(f"{args.hardware}*.yaml"))
            if matches:
                cfg = load_stack_config(matches[0])
            else:
                cfg = None
        else:
            cfg = None
    if cfg is not None:
        if args.host is not None:
            cfg.gateway_host = args.host
        if args.port is not None:
            cfg.gateway_port = args.port
        if args.hardware != "auto":
            cfg.hardware.profile = args.hardware
    return cfg


def run_serve(args: argparse.Namespace, raw_argv: Sequence[str] | None = None) -> int:
    """Delegate execution to ``ruainfer.orchestrator.launcher``."""
    try:
        launcher = import_module("ruainfer.orchestrator.launcher")
    except ImportError as exc:
        print(
            f"error: ruainfer.orchestrator.launcher is unavailable: {exc}",
            file=sys.stderr,
        )
        return 1

    try:
        if hasattr(launcher, "serve_from_args"):
            return int(launcher.serve_from_args(args))
        if hasattr(launcher, "launch_stack"):
            cfg = _resolve_stack_config(args)
            roles = (
                [r.strip() for r in args.roles.split(",") if r.strip()]
                if args.roles
                else None
            )
            return int(
                launcher.launch_stack(
                    cfg,
                    stack=args.stack,
                    hardware=args.hardware,
                    host=args.host,
                    port=args.port,
                    roles=roles,
                    dry_run=args.dry_run,
                )
            )
        if hasattr(launcher, "main"):
            return int(launcher.main(list(raw_argv) if raw_argv is not None else None))
    except RUAInferError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        "error: ruainfer.orchestrator.launcher exposes no known entrypoint",
        file=sys.stderr,
    )
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``ruainfer-serve``."""
    parser = build_parser()
    raw = list(argv) if argv is not None else None
    args = parser.parse_args(raw)
    return run_serve(args, raw)


if __name__ == "__main__":
    sys.exit(main())
