# RUAInfer Agent Instructions

RUAInfer is a standalone, role-based embodied inference serving engine, protocol, and client SDK.

## Repository Architecture

- **Strict Decoupling**: `ruainfer/` MUST NEVER import `rpent` or `robots`. All communication with external robot/agent runtimes happens over RUAInfer Protocol v1 (`GET /v1/ruainfer/manifest`, OpenAI HTTP for `planner` / `observer`, and Dual-Codec Role RPC for `grounder.*` / `segmenter.*` / `am_actor.*` / `custom.*`).
- **Pure Role Abstractions**:
  - Built-in roles: `planner`, `observer`, `grounder`, `segmenter`
  - Reserved extensible roles: `am_actor`, `custom`
  - Never expose model-specific RPC namespaces (`molmo.*`, `fast_perception.*`, `sam3.*`) over the wire.
- **Unified Pixel Convention**:
  - `point_xy = [x, y]` (`[col, row]`)
  - `box_xyxy = [x1, y1, x2, y2]`
- **Lightweight Core & Lazy Imports**:
  - Core `pyproject.toml` dependencies are strictly CPU-lightweight (`httpx`, `msgpack`, `numpy`, `PyYAML`, `pydantic`).
  - Heavy GPU dependencies (`torch`, `vllm`, `sglang`) must be imported lazily so `import ruainfer` and all CPU unit tests work without CUDA.

## Code Style & Checks

- Every `.py` and `.sh` file must include the Apache-2.0 copyright header (`# Copyright 2026 The RUAInfer Authors.`).
- Every package directory under `ruainfer/` and `tests/unit_tests/` must have `__init__.py`.
- Follow `ruff` rules in `pyproject.toml` (`line-length = 88`, `target-version = "py311"`, `CPY001`, Google-style docstrings).
- Run layout checks with `./tests/tooling/run.sh layout` and unit tests with `pytest tests/unit_tests`.
