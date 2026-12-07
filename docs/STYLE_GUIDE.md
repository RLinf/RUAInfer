# RUAInfer Documentation Style Guide

## Core Principles

1. **Bilingual Parity**: Keep `docs/source-en/` and `docs/source-zh/` structurally aligned with matching page paths and section coverage.
2. **Strict Honesty on Benchmarks**:
   - Every reported latency, throughput, VRAM, or success-rate figure MUST match an archived file under `benchmarks/results/`.
   - Never fabricate, extrapolate, or fill in unmeasured results. Mark unmeasured hardware, engines, or E2E suites as `TBD` and keep the Pending Measurements Checklist up to date.
   - Always note caveats (for example, H100 `DFlash2` `8.25 ms/step` used synthetic/dummy draft weights; B300 is strictly 1-GPU).
3. **Locked Protocol & Architecture Terminology**:
   - Refer to the six `ModelRole` values (`planner`, `observer`, `grounder`, `segmenter`, `am_actor`, `custom`) and `RUAInfer Protocol v1` (`GET /v1/ruainfer/manifest`, `grounder.*`, `segmenter.*`, `am_actor.*`, `custom.*`).
   - Do not reference legacy model-specific RPC names (`molmo.*`, `fast_perception.*`, `sam3.*`).
   - Always state pixel coordinates as `point_xy = [x, y]` (`[col, row]`) and `box_xyxy = [x1, y1, x2, y2]`.
4. **Warning-Free Build Gate**: Both language trees must build cleanly with warnings treated as errors (`-W --keep-going`):

```bash
sphinx-build -b html -E -N -W --keep-going docs/source-en docs/build/html-en
sphinx-build -b html -E -N -W --keep-going docs/source-zh docs/build/html-zh
```
