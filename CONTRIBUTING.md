# Contributing to RUAInfer

Thanks for contributing to **RUAInfer**. This guide covers setting up a local development environment, repository invariants, required checks, and pull request conventions.

## 1. Development Workflow

### Step 1: Fork and Clone

Fork [RLinf/RUAInfer](https://github.com/RLinf/RUAInfer) on GitHub, clone your fork, and add `upstream`:

```bash
git clone https://github.com/<your-username>/RUAInfer.git
cd RUAInfer
git remote add upstream https://github.com/RLinf/RUAInfer.git
```

Create a topic branch from `main` for each change:

```bash
git checkout -b feat/my-change
```

### Step 2: Set Up a Lightweight CPU Dev Environment

RUAInfer keeps core dependencies (`httpx`, `msgpack`, `numpy`, `PyYAML`, `pydantic`) strictly CPU-lightweight so development, protocol tests, and documentation builds run without CUDA, `torch`, `vllm`, or `sglang`:

```bash
./ruainfer-install.sh --venv .venv-dev --extras dev,docs
source .venv-dev/bin/activate
pre-commit install
```

For GPU serving or quantization work, install the optional serving extras (`--extras vllm,dev` or `--extras sglang,dev`) or use the hardware-specific setup scripts under `scripts/env_setup/`.

### Step 3: Respect Architectural Invariants

- **Strict decoupling from RPent.** `ruainfer/` MUST NEVER import `rpent` or `robots`. All communication with external embodied agents uses HTTP and **RUAInfer Protocol v1** (`GET /v1/ruainfer/manifest`, OpenAI-compatible HTTP for `planner` / `observer`, and role RPC for `grounder.*` / `segmenter.*` / `am_actor.*` / `custom.*`).
- **Pure role-based RPC contracts.** Never introduce or re-expose model-specific RPC namespaces (`molmo.*`, `fast_perception.*`, `sam3.*`) over the wire. Always use `grounder.*`, `segmenter.*`, `am_actor.*`, or `custom.*`.
- **Unified pixel coordinates.** All public APIs, schemas, and adapters use `point_xy = [x, y]` (`[col, row]`) and `box_xyxy = [x1, y1, x2, y2]`. If an internal model uses `[row, col]`, convert inside the model adapter without leaking inverted coordinates over the wire.
- **Lazy GPU imports.** Defer `torch`, `vllm`, `sglang`, and CUDA extension imports until serving or kernel execution time so `import ruainfer`, CLI help, config validation, and CPU unit tests run cleanly without a GPU.
- **Copyright headers and package layout.** Every `.py` and `.sh` file must carry the Apache-2.0 header (`# Copyright 2026 The RUAInfer Authors.`), and every Python package directory under `ruainfer/` and `tests/unit_tests/` must include `__init__.py`.
- **Code style and tests.** Follow Ruff formatting and lint rules in `pyproject.toml` (`line-length = 88`, `target-version = "py311"`, `CPY001`, Google-style docstrings). New features and fixes must include CPU-runnable unit tests using fake/mock adapters under `tests/unit_tests/`.

### Step 4: Run Checks and Update Docs

Run all required checks before opening a pull request:

```bash
# Format and lint the repository
pre-commit run --all-files

# Validate repository layout, import boundaries, and protocol invariants
./tests/tooling/run.sh layout

# Run all offline CPU unit tests
pytest tests/unit_tests -v

# Check serving configs and runtime diagnostics
ruainfer doctor
```

When changing user-facing behavior, CLI flags, configs, or benchmark results:

- Follow [docs/STYLE_GUIDE.md](docs/STYLE_GUIDE.md) and keep `docs/source-en/` and `docs/source-zh/` synchronized;
- Never invent or extrapolate unmeasured benchmark numbers—archive raw JSON outputs under `benchmarks/results/` and mark unmeasured cells as `TBD`;
- Build both Sphinx language trees with warnings treated as errors:

```bash
sphinx-build -b html -E -N -W --keep-going docs/source-en docs/build/html-en
sphinx-build -b html -E -N -W --keep-going docs/source-zh docs/build/html-zh
```

### Step 5: Commit and Open a Pull Request

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>(<optional-scope>): <description>
```

Common types include `feat`, `fix`, `docs`, `test`, `ci`, `refactor`, `perf`, `style`, `build`, and `chore`. For example:

```text
feat(engines): add sglang launch command builder for h100
fix(protocol): unlink shm handle after rpc error
docs(benchmarks): archive verified a800 dflash2 metrics
```

Push your branch and open a pull request against `RLinf/RUAInfer:main`. Include a summary of the change, linked issues, automated CPU checks run, and any GPU/E2E verification performed.

## 2. Project Guardrails

- Never weaken or delete failing tests just to pass CI.
- Never commit credentials, logs, model weights, or unverified benchmark claims.
- Required unit tests and layout checks must not depend on network access, live model endpoints, or GPUs.

## 3. Responsible Use of AI

AI coding tools are welcome, but contributors remain the authors and are fully responsible for everything they submit:

- Read and verify the entire diff before posting;
- Run the code and tests yourself;
- Keep pull requests focused, clean, and reviewable.

## 4. Getting Help

- Report bugs or request features in [GitHub Issues](https://github.com/RLinf/RUAInfer/issues).
