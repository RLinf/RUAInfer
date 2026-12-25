<br/>
<br/>
<div align="center">
  <img src="assets/ruainfer_logo.png" alt="RUAInfer" width="560"/>
</div>

<br/>
<br/>
<div align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"></a>
  <a href="https://rlinf.github.io/RUAInfer/en/"><img src="https://img.shields.io/badge/Docs-English-purple.svg" alt="English Docs"></a>
  <a href="https://rlinf.github.io/RUAInfer/zh/"><img src="https://img.shields.io/badge/文档-简体中文-red.svg" alt="Chinese Docs"></a>
  <br/>
  <a href="README.md"><img src="https://img.shields.io/badge/lang-English-blue.svg" alt="English"></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/语言-简体中文-red.svg" alt="简体中文"></a>
</div>

<h1 align="center">
  <sub>RUAInfer: Inference Infrastructure for Robot-Use-Agent (RUA)</sub>
</h1>

**RUAInfer** is an inference infrastructure built for multi-agent **Robot-Use-Agent (RUA)** systems such as [RPent](https://github.com/RLinf/RPent). Sitting cleanly between upper-layer RUA frameworks and underlying general-purpose serving engines (such as **vLLM**, **SGLang**, and edge runtimes like **Strata9**), RUAInfer decouples robot control loops and agent planning from GPU serving—turning general inference engines into a unified, role-oriented runtime for real-time physical closed-loop execution.

<div align="center">
<table>
  <tr>
    <td align="center" width="54%">
      <a href="assets/demo_real_compare.mp4">
        <img src="assets/demo_real_compare.gif" alt="Real-World Sync vs Async Comparison" width="100%"/>
      </a>
      <br/>
      <sub><b>Real-World</b>: Sync (No Observer, 33.5s) vs. Async (RUAInfer + Observer, 17.6s) — <a href="assets/demo_real_compare.mp4">MP4</a></sub>
    </td>
    <td align="center" width="46%">
      <a href="assets/demo_sim_compare.mp4">
        <img src="assets/demo_sim_compare.gif" alt="Simulation Sync vs Async Comparison" width="100%"/>
      </a>
      <br/>
      <sub><b>Simulation (LIBERO-Dynamic)</b>: Sim Sync (No Observer, 23.2s) vs. Sim RUAInfer + Observer (15.3s) — <a href="assets/demo_sim_compare.mp4">MP4</a></sub>
    </td>
  </tr>
</table>
</div>

<div align="center">
  <img src="assets/RUAInfer_Lento.gif" alt="RUAInfer Lento" width="100%"/>
</div>

---

## What's NEW!

- [2026/12] 🔥 **First to Support RUA-R1 Inference Acceleration (8× H100, SGLang 0.5.22 + DFlash2)**: Shipped first-out-of-the-box inference acceleration support for **RUA-R1** (`configs/rua_r1/h100_8gpu_sglang_dflash2.yaml`, `TP=8`), aligning SGLang `dflash`/`dflash2` speculative decoding and verified H100 optimizations (`fa3`, `mamba-ssm-dtype`, `extra_buffer_lazy`, NCCL NVLS) to reach **473.03 tok/s** decode in lossless BF16 (**2.69×** decode / **2.02×** warm E2E vs. BF16 NoSpec `TP=8`) and **590.00 tok/s** (**3.35×** decode) with opt-in FP8 Block128. See [Hardware Profiles & Kernels](https://rlinf.github.io/RUAInfer/en/rst_source/hardware/index.html).
- [2026/12] 🔥 **PEAR Blackwell Megakernel + Four-Six NVFP4 + DFlash2 Integration (1× B300)**: Integrated upstream MIT HAN Lab [PEAR](https://github.com/mit-han-lab/pear) SM103a persistent megakernels alongside upstream **Four-Six** NVFP4/FP8 PTQ and **DFlash2** into RUAInfer's multi-role vLLM serving stack, reaching **1,196.9 tok/s** dual-image multimodal decode (**1,282.7 tok/s** text-only, TTFT **51.65 ms**, **1.87×** vs. NVFP4+DFlash2 without megakernel, 100% AST match). See [Hardware Profiles & Kernels](https://rlinf.github.io/RUAInfer/en/rst_source/hardware/index.html).
- [2026/12] 🔥 **Single-GPU 3-Service CUDA MPS Co-Location**: Generic CUDA MPS orchestration (`ruainfer/orchestrator/mps.py`) co-locates `Qwen3.8-27B`, `Molmo2-8B-NVFP4`, and vLLM-pooled `FastSAM-x + SigLIP2` on a single B300, cutting combined 1-turn cycle latency by **36.1%** (`706.4 ms → 451.1 ms` p50) and saving **9.5 GiB** VRAM (`184.7 → 175.2 GiB`). See [Stacks, Engines & MPS](https://rlinf.github.io/RUAInfer/en/rst_source/architecture/stacks.html).
- [2026/12] 🔥 **Low-Latency Perception Acceleration (`point_ngram` & CUDA-Graphed Pooling)**: Added `point_ngram` speculative decoding for `Molmo2-8B` (**60.5 ms** warm on B300, **91.6 ms** on H100, **145.6 ms** on A800, `0 px` drift) and CUDA-Graphed `FastSAM-x + SigLIP2` pooling (**17.7 ms** parity / **29.1 ms** RPC E2E on B300 — **5.43× / 3.22×** speedup; **9.26 ms** on H100; **21.9 ms** on A800). See [Benchmarks](https://rlinf.github.io/RUAInfer/en/rst_source/benchmarks/index.html).
- [2026/12] 🔥 **8× H100 (SM90) Fused Hopper Kernels & 8× A800 (SM80) DFlash2**: Shipped SM90 custom CUDA kernels (GDN MTP / Split-V, MNNVL AR+Norm, fused QK-Norm/MRoPE/Gate) reaching **522.1 tok/s** FP8 / **430.1 tok/s** BF16 multimodal decode (`DP=2×TP=4` up to **14,323.2 tok/s** at `c=128`), plus 8× A800 BF16 DFlash2 (`K=7`) reaching **574.5 tok/s** (`0.344 s` tool-call p50). See [Hardware Profiles & Kernels](https://rlinf.github.io/RUAInfer/en/rst_source/hardware/index.html).
- [2026/12] 🔥 **RUA-Native v3 Control Plane & Zero-Copy `/dev/shm` Data Plane**: Added lightweight discovery & lifecycle gateway (`GET /v1/ruainfer/manifest`, `GET /health`, `GET /v1/ruainfer/metrics`, `POST /v1/admin/shutdown`), direct native OpenAI endpoints, `ruainfer.connect()` Python SDK, same-host `/dev/shm` zero-copy `ShmMediaStore` (`file://` + `np.memmap`), and dual-codec `msgpack` Role RPC. See [Serving Interfaces & Role Contracts](https://rlinf.github.io/RUAInfer/en/rst_source/architecture/protocol.html).
- [2026/12] 🔥 **RPent-Lento × RUAInfer 3-Seed NVFP4 Closed-Loop Evaluation**: Full 3-seed `LIBERO-Dynamic` (`0.03 m/s`, L1, `max_steps=2000`, 120 eps per system on 1× B300) reaches **49.17% (59/120, ±5.77 pp)** for **Lento-Async** (`RUAInfer NVFP4+DFlash2`, `T=0.8`, mean obs latency **0.123 s**, **70.0%** on `LIBERO-Object`) vs. **36.67% (44/120, ±9.46 pp)** for **Native PEAR** (`Qwen3.8-27B-PEAR-NVFP4` + `DFlash2`) (**+12.50 pp**, **2.41×** faster per episode: `194.9 s` vs `468.8 s`). See the [Leaderboard](#leaderboard--verified-benchmarks).
- [2026/12] 🔥 **Initial Open-Source Release & Bilingual Docs**: Released standalone CPU core + `RUAInferClient` SDK, `Lento` stack configs (A800/H100/B300), pluggable `vLLM` / `SGLang` / `Strata9` / `PyTorch` engine registry, and online docs: [English](https://rlinf.github.io/RUAInfer/en/) · [简体中文](https://rlinf.github.io/RUAInfer/zh/).

---

## Architecture

<div align="center">
  <a href="assets/architecture.pdf"><img src="assets/architecture.png" alt="RUAInfer Architecture" width="100%"/></a>
</div>

- See [Architecture & Role Contracts Docs](https://rlinf.github.io/RUAInfer/en/rst_source/architecture/protocol.html) and [Stack & Hardware Matrix](https://rlinf.github.io/RUAInfer/en/rst_source/hardware/index.html) for full schemas and wire envelopes.

---

## Why RUAInfer?

Robot-Use-Agents (RUA) are not single-turn chatbots—they are real-time, closed-loop physical systems where heterogeneous models (planners, observers, grounders, segmenters, and action models) must collaborate continuously under strict latency budgets. RUAInfer is built around four core principles:

- **Inference–Control Decoupling**: Keep GPU serving, multi-model co-location, and hardware-specific acceleration completely isolated from robot control loops and agent logic—connect any RUA framework (RPent, ROS, or custom stacks) over standard protocols.
- **Role-First, Model-Agnostic Abstraction**: Program against stable embodied roles (`planner`, `observer`, `grounder`, `segmenter`, `am_actor`, `custom`) rather than brittle model-specific APIs, so underlying models can evolve without touching agent code.
- **Built for Continuous Physical Loops**: Treat shared multi-camera observations, low-latency binary transport, and real-time request lifecycle control as first-class inference primitives—not afterthoughts bolted onto chat-serving engines.
- **Engine- & Hardware-Agnostic Core**: Pair a unified orchestration layer with pluggable serving engines (`vLLM`, `SGLang`, `Strata9`, `PyTorch`) so the same RUA stack scales seamlessly from edge devices to single-GPU and multi-GPU datacenter nodes.

---

## Quick Start

### 1. Installation & Local Model Weights

Install the lightweight CPU core + client SDK (zero GPU/CUDA packages required):

```bash
git clone https://github.com/RLinf/RUAInfer.git
cd RUAInfer
./ruainfer-install.sh --venv .venv
source .venv/bin/activate
```

For GPU serving nodes, add `--extras vllm` (or `--extras sglang`), inspect hardware with `ruainfer doctor`, download your model weights locally, and export B300 NVFP4 checkpoints if needed via `scripts/quantize/`:

```bash
ruainfer doctor

# Optional (1x B300): quantize Qwen3.8-27B / Molmo2-8B to local NVFP4 directories
python scripts/quantize/export_qwen38_nvfp4.py --src /path/to/models/Qwen3.8-27B-PEAR --dst /path/to/models/Qwen3.8-27B-PEAR-NVFP4
```

Point all model & checkpoint paths explicitly inside your stack YAML (`configs/stacks/lento/*.yaml` — no hidden downloads at runtime).

### 2. Serve the `Lento` Stack (Config-Driven)

Launch all four roles (`planner`, `observer`, `grounder`, `segmenter`) behind `http://127.0.0.1:8080`:

```bash
# 1x B300 (CUDA MPS enabled)
ruainfer serve --config configs/stacks/lento/b300_1gpu.yaml

# 8x H100 / 8x A800
ruainfer serve --config configs/stacks/lento/h100_8gpu.yaml
ruainfer serve --config configs/stacks/lento/a800_8gpu.yaml
```

### 3. Connect RPent or Build Your Own Tool-Calling Robot-Use-Agent

- **Connect RPent** (zero `ruainfer` dependency in RPent):

```bash
rpent --robot libero --planner stateless --ruainfer-url http://127.0.0.1:8080
```

- **Build your own Tool-Calling Robot-Use-Agent** — works just like a Computer-Use-Agent, except the `planner` LLM calls RUAInfer perception tools (`grounder` + `segmenter`) alongside your robot's `grasp` / `place` actuators (full runnable example in [`examples/minimal_harness.py`](examples/minimal_harness.py)):

```python
import json
from openai import OpenAI
import ruainfer

with ruainfer.connect("http://127.0.0.1:8080") as rua:
    planner = OpenAI(base_url=rua.endpoints.planner.base_url, api_key="EMPTY")
    messages = [{"role": "user", "content": "Pick up the black bowl and put it on the white plate."}]

    while not robot.is_done():
        # 1. Write the frame once to /dev/shm (file:// for VLM & zero-copy mmap for perception)
        ref = rua.shm.put_rgb(robot.get_camera_rgb())
        # 2. Planner chooses the next tool (locate_object / grasp / place)
        msg = planner.chat.completions.create(model=rua.endpoints.planner.model_id, messages=messages, tools=ROBOT_TOOLS).choices[0].message
        tc = msg.tool_calls[0]
        args = json.loads(tc.function.arguments)

        # 3. Dispatch: perception tools hit RUAInfer; action tools move the robot
        if tc.function.name == "locate_object":
            pt = rua.endpoints.grounder.ground(ref, query=args["query"])
            seg = rua.endpoints.segmenter.segment(ref, point_xy=pt.point_xy)
            result = {"point_xy": pt.point_xy, "box_xyxy": seg.boxes_xyxy[0]}
        elif tc.function.name == "grasp":
            result = robot.grasp(args["point_xy"], args["box_xyxy"])
        elif tc.function.name == "place":
            result = robot.place(args["point_xy"])

        # 4. Return tool output to planner for the next turn
        messages += [msg, {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)}]
```

```bash
# Run the complete 4-turn pick-and-place tool-calling loop locally on CPU:
python examples/minimal_harness.py --sim-only
```

---

## Leaderboard & Verified Benchmarks

> **Honesty Policy**: Every number below comes directly from archived measurements in [`benchmarks/results/`](benchmarks/results/). Unmeasured hardware, engines, or E2E suites are strictly marked **`TBD`** in the [Pending Measurements Checklist](#pending-measurements-checklist).

<div align="center">
  <img src="assets/leaderboard-en.svg" alt="RUAInfer Benchmark Leaderboard" width="100%"/>
</div>

<details>
<summary>Detailed Per-Platform Breakdown Tables & Archived JSON Evidence</summary>

### 1. Inference Speedup Summary (Per Hardware Platform)

#### 8× NVIDIA A800-SXM4-80GB (SM80, NV8, Pure BF16, `vllm==0.28.0`)

Source: [`benchmarks/results/a800/`](benchmarks/results/a800/)

| Role / Component | Baseline | RUAInfer Optimized | Measured Speedup / Metric | Evidence File |
|---|---|---|---|---|
| **Planner (`Qwen3.8-27B`, TP=8, BF16)** | Phase-2 `MTP5` (`0.4227 s`, `428.19 tok/s` decode) | **`a800_t2_coloc_sota` (`DFlash2 K=7`)** | **`0.3443 s`** tool-call p50 (`-18.5%`), **`574.48 tok/s`** stream decode (`1.34×`), `7.50 tok/step` accept len, `12/12` AST identical | [`vllm_final_a800_t2_coloc_sota_dflash2.json`](benchmarks/results/a800/vllm_final_a800_t2_coloc_sota_dflash2.json) |
| **Planner Concurrency Sweep (TP=8)** | `spec=none` @ `c=1`: `96.13` (MM) / `107.14` (text) tok/s | `DFlash2` (`c=1`) / `MTP3` (`c=32`) / `none` (`c=64`) | `c=1`: **`184.48` / `240.34 tok/s`** (`1.92×` / `2.24×`); `c=32`: **`1,300.74` / `2,410.35 tok/s`**; `c=64`: **`1,292.25` / `3,184.21 tok/s`** | [`_dflash2_low_conc_32.json`](benchmarks/results/a800/vllm_final_a800_dflash2_low_conc_32.json), [`_t4_med_conc_32.json`](benchmarks/results/a800/vllm_final_a800_t4_med_conc_32.json), [`_t4_high_conc_32.json`](benchmarks/results/a800/vllm_final_a800_t4_high_conc_32.json), [`_t4_high_conc_64.json`](benchmarks/results/a800/vllm_final_a800_t4_high_conc_64.json) |
| **Grounder (`Molmo2-8B`, GPU 6, BF16)** | `M0_vllm_json_nospec` (`303.88` Cold-1 / `217.67 ms` Warm-B2) | **`M2_point_ngram_shm_msgpack`** | **`224.89 ms`** Cold-1 (`1.35×`), **`145.58 ms`** Warm-B2 (`1.49×` vs Warm-B2, `2.24×` vs Cold-B2 `326.55 ms`), `0.00 px` drift | [`a800_molmo_ablation.json`](benchmarks/results/a800/a800_molmo_ablation.json) |
| **Segmenter (`FastSAM-x + SigLIP2`, GPU 7)** | `F0_eager_json` (`52.42 ms` E2E p50, `1,615 MiB`) | **`F2_cg_fp16_shm_msgpack`** | **`21.91 ms`** E2E p50 (**`2.39×`**), `3,613 MiB`, IoU `1.000`, Top-1 `100%` | [`a800_fastsam_ablation.json`](benchmarks/results/a800/a800_fastsam_ablation.json) |
| **3-Service Colocated Preflight** | — | Qwen TP=8 + Molmo GPU 6 + FastSAM GPU 7 | **8/8 perception + 5/5 Qwen passed** (full E2E latency bench: `TBD`) | [`a800_3vllm_colocated_preflight.json`](benchmarks/results/a800/a800_3vllm_colocated_preflight.json) |

#### 8× NVIDIA H100 80GB HBM3 (SM90, NVLink, `vllm==0.28.0` + SM90 Kernels)

Source: [`benchmarks/results/h100/`](benchmarks/results/h100/)

| Role / Component | Baseline | RUAInfer Optimized | Measured Speedup / Metric | Evidence File |
|---|---|---|---|---|
| **Planner (`Qwen3.8-27B`, TP=8, Pure BF16)** | `h100_t0_tp8_safe` (`0.3223 s` p50, `366.9 tok/s` MM decode) | **`h100_t2_tp8_sota` (MTP5 + SM90 Kernels)** | **`0.2941 s`** tool p50 (`431.8 tok/s` E2E), **`430.1 tok/s`** MM decode (`max 459.0`), `c=32` `4,788.4 tok/s`, exact AST | [`vllm_028_summary.json`](benchmarks/results/h100/vllm_028_summary.json) |
| **Planner (`Qwen3.8-27B`, TP=8, FP8)** | `h100_t0_tp8_safe` | **`h100_t3_tp8_fp8` (FP8 + BF16 SSM, MTP5)** | **`522.1 tok/s`** MM decode (`1.42×`), `437.1 tok/s` E2E | [`vllm_028_summary.json`](benchmarks/results/h100/vllm_028_summary.json) |
| **Planner High-Concurrency (`DP=2×TP=4`)** | — | **`h100_t4_dp2_tp4_fp8` (FP8 + MTP1)** | `c=128`: **`14,323.2 tok/s`** output (`17,893.9 tok/s` total) | [`vllm_028_summary.json`](benchmarks/results/h100/vllm_028_summary.json) |
| **Planner `DFlash2` on H100** | — | `h100_t2_tp8_dflash2` *(synthetic/dummy draft weights)* | **`8.25 ms/step`** (`121.2 steps/s`, `5/5` preflight); real checkpoint tok/s is **`TBD`** | [`vllm_028_summary.json`](benchmarks/results/h100/vllm_028_summary.json) |
| **Grounder (`Molmo2-8B`, GPU 6)** | `M0_molmo_safe_json_nospec` (`165.14` 1C-Cold / `130.77 ms` B2-Cached) | **`M3b` (BF16 + `point_ngram` + ViT CG)** / `M4` (FP8 opt-in) | `M3b`: **`133.83 ms`** 1C-Cold / **`91.64 ms`** B2-Cached (`1.43×`, `0 px` drift); `M4` FP8: **`78.30 ms`** B2-Cached (`1.67×`) | [`perception_vllm_ablations.json`](benchmarks/results/h100/perception_vllm_ablations.json) |
| **Segmenter (`FastSAM-x + SigLIP2`, GPU 7)** | `F0_fastsam_safe_json_eager` (`23.07 ms` 1-cam / `36.61 ms` 2-cam) | **`F1_fastsam_sota_fp16_cg`** | **`9.26 ms`** 1-cam (**`2.49×`**) / **`14.52 ms`** 2-cam (**`2.52×`**), `4,230 MiB` | [`perception_vllm_ablations.json`](benchmarks/results/h100/perception_vllm_ablations.json) |
| **3-Service Colocated (`h100_all_tp8_coloc_sota`)** | — | Qwen TP=8 + Molmo GPU 6 + FastSAM GPU 7 | Qwen **`0.2938 s`** (`430.63 tok/s`), Molmo **`91.31 ms`**, FastSAM **`14.01 ms`** | [`perception_vllm_ablations.json`](benchmarks/results/h100/perception_vllm_ablations.json) |

#### 1× NVIDIA B300 (SM103a, 275 GiB HBM3e — **1-GPU ONLY**)

Source: [`benchmarks/results/b300/`](benchmarks/results/b300/)

| Role / Component | Baseline | RUAInfer Optimized | Measured Speedup / Metric | Evidence File |
|---|---|---|---|---|
| **Planner (`Qwen3.8-27B-r32`, 1×B300)** | vLLM NVFP4+DFlash2 w/o Megakernel (`219.07 ms`, `579.72 tok/s`) / BF16 Megakernel (`240.19 ms`, `528.76 tok/s`) | **Integrated [PEAR](https://github.com/mit-han-lab/pear) SM103a Megakernel + Four-Six NVFP4/FP8 + DFlash2** | TTFT **`51.65 ms`** (mm) / `38.37 ms` (text), L1 p50 **`117.33 ms`** (**`1,082.41 tok/s`**, **`1.87×`**), Long-Decode **`1,196.90–1,282.71 tok/s`**, `157,012 MiB`, `100%` AST/exact match | [`r32_nvfp4_in_tree_megakernel.json`](benchmarks/results/b300/r32_nvfp4_in_tree_megakernel.json) |
| **Planner Multi-Conc (`1×B300`, no Megakernel)** | — | `r32_nvfp4_conc` | `c=1`: `581.14 tok/s`, `c=4`: `639.18 tok/s`, `c=8`: **`968.95 tok/s`** | [`r32_nvfp4_conc.json`](benchmarks/results/b300/r32_nvfp4_conc.json) |
| **Grounder (`Molmo2-8B-NVFP4`, 1×B300)** | `B0_R2_JSON_Baseline` (`149.90` Cold-1 / `169.69 ms` B2-Cold) | **`P0` (NVFP4 + `point_ngram`)** / `B2` (`msgpack`) | **`60.47 ms`** Single-Warm (`47.39 ms` prewarm, `73.59 ms` Batch2-Warm) / `123.08 ms` Cold-1 (`27,902–44,450 MiB`) | [`p0_molmo_ablation.json`](benchmarks/results/b300/p0_molmo_ablation.json), [`round3_molmo_ablation.json`](benchmarks/results/b300/round3_molmo_ablation.json) |
| **Segmenter (`FastSAM-x + SigLIP2`, vLLM pooling)** | `F0_Legacy_InProcess` (`95.55 ms` mean / `95.79 ms` p50, `2,450 MiB`) | **`F1_vLLM_Parity`** / **`F3_vLLM_RPC_E2E`** | `F1`: **`17.60 ms`** mean / `17.73 ms` p50 (**`5.43×`**); `F3` RPC E2E: **`29.63 ms`** mean / `29.09 ms` p50 (**`3.22×`**), `4,142 MiB` | [`fastsam_vllm_ablation.json`](benchmarks/results/b300/fastsam_vllm_ablation.json) |
| **Segmenter (`SAM3`, vLLM CG + Pair16 + msgpack)** | `A0_R2_JSON_B1_BF16` (`146.86 ms` 2×7 / `25.22 ms` point) | **`A2_SAM1_SAM2_Msgpack_B2_BF16`** | **`106.21 ms`** 2×7 / **`11.81 ms`** point (`9,962 MiB`, IoU `0.99959`) | [`round3_sam3_ablation.json`](benchmarks/results/b300/round3_sam3_ablation.json) |
| **3-Service Single-GPU MPS Colocated (2-Task LIBERO)** | `Legacy_Baseline` (`SAM3`, `701.27 ms` p50, `184.7 GiB`) / `P0` (`SAM3`, `499.52 ms` p50, `181.4 GiB`) | **`FastSAM_vLLM_3vLLM_MPS_Lazy`** (3×`VLLM::EngineCore` + CUDA MPS) | Combined 1-turn p50 **`451.10 ms`** (Qwen `343.69 ms`, Molmo `74.06 ms`, FastSAM `33.36 ms`), **`175,170 MiB`** (`175.2 GiB`: `-6.25 GiB` vs `P0` SAM3 `181.4 GiB`, `-9.55 GiB` vs `Legacy_Baseline`) | [`fastsam_vllm_libero_e2e.json`](benchmarks/results/b300/fastsam_vllm_libero_e2e.json), [`p0_libero_e2e_ablation.json`](benchmarks/results/b300/p0_libero_e2e_ablation.json) |

#### Other Hardware & Engines

| Platform / Engine | Status | Notes |
|---|---|---|
| **RTX 4090 (SM89, up to 8 GPUs)** | **`TBD`** | Placeholder hardware profile [`configs/hardware/rtx4090.yaml`](configs/hardware/rtx4090.yaml); no benchmark runs yet. |
| **Domestic GPUs (Ascend / DCU / MetaX / etc.)** | **`TBD`** | Placeholder hardware profile [`configs/hardware/domestic.yaml`](configs/hardware/domestic.yaml); backend & benchmarks pending. |
| **SGLang Engine Backend** | **`TBD`** | Pluggable [`SGLangEngineBackend`](ruainfer/engines/sglang/backend.py) slot provided; comparative SGLang benchmarks not yet measured. |
| **Strata9 Edge Engine** | **`TBD`** | Pluggable [`Strata9EngineBackend`](ruainfer/engines/strata9/backend.py) slot provided for on-device inference; edge benchmarks not yet measured. |

---

### 2. End-to-End LIBERO / LIBERO-Dynamic Evaluation

Source: [`benchmarks/results/e2e/libero_dynamic_b300_baseline_120_summary.json`](benchmarks/results/e2e/libero_dynamic_b300_baseline_120_summary.json)

| Hardware | Benchmark Suite | Configuration | `SR@600` (Strict) | `SR@1000` | `SR@2000` (Extended) | Mean Observer Latency | Status |
|---|---|---|---:|---:|---:|---:|---|
| **1× B300** | `LIBERO-Dynamic` (40 tasks × L1 × traj00 × `{0.03, 0.06, 0.09 m/s}`, 120 eps) | `RPent Async @ 69a070b` Serial Baseline (`max_steps=2000`) | **7.50%** (9/120) | **15.83%** (19/120) | **30.83%** (37/120) | `0.1724 s` (`54,428` ok, `0` err) | **Verified** |
| **1× B300** | `LIBERO-Dynamic` (`0.03 m/s`, L1, 3 seeds × 40 = 120 eps) | **`Lento-Async`** (`RPent-Lento × RUAInfer NVFP4+DFlash2`, `T=0.8`) | — | — | **49.17%** (59/120, ±5.77pp) | `0.123 s` (`60,879` ok, `0` err) | **Verified** ([summary](benchmarks/results/e2e/libero_dynamic_b300_lento_vs_pear_nvfp4_3seeds_003_summary.json)) |
| **1× B300** | `LIBERO-Dynamic` (`0.03 m/s`, L1, 3 seeds × 40 = 120 eps) | **`PEAR-Native`** (`Qwen3.8-27B-PEAR-NVFP4` + `DFlash2`) | — | — | **36.67%** (44/120, ±9.46pp) | — | **Verified** ([summary](benchmarks/results/e2e/libero_dynamic_b300_lento_vs_pear_nvfp4_3seeds_003_summary.json)) |
| **1× B300** | Standard `LIBERO` / `LIBERO-PRO` (40 tasks) | RUAInfer + RPent | — | — | `TBD` | `TBD` | **`TBD`** |
| **8× A800** | `LIBERO` / `LIBERO-Dynamic` | RUAInfer + RPent | `TBD` | `TBD` | `TBD` | `TBD` | **`TBD`** |
| **8× H100** | `LIBERO` / `LIBERO-Dynamic` | RUAInfer + RPent | `TBD` | `TBD` | `TBD` | `TBD` | **`TBD`** |
| **RTX 4090 / Domestic** | `LIBERO` / `LIBERO-Dynamic` | RUAInfer + RPent | `TBD` | `TBD` | `TBD` | `TBD` | **`TBD`** |



#### Per-Suite `LIBERO-Dynamic` (`0.03 m/s`, L1, 3 Seeds × 40 = 120 eps, NVFP4): `Lento` vs. `PEAR-Native`

Source: [`libero_dynamic_b300_lento_vs_pear_nvfp4_3seeds_003_summary.json`](benchmarks/results/e2e/libero_dynamic_b300_lento_vs_pear_nvfp4_3seeds_003_summary.json)

| Suite | `Lento` SR (Mean Wall, Sim Lat) | `PEAR-Native` SR (Mean Wall, Sim Lat) | Delta (`Lento − PEAR`) |
|---|---:|---:|---:|
| **`LIBERO-Spatial`** (30 eps) | **30.00%** (9/30 · `282.0 s`, `50.3 s`) | **40.00%** (12/30 · `547.8 s`, `199.8 s`) | **−10.00 pp** |
| **`LIBERO-Object`** (30 eps) | **70.00%** (21/30 · `142.2 s`, `30.5 s`) | **46.67%** (14/30 · `402.0 s`, `186.3 s`) | **+23.33 pp** |
| **`LIBERO-Goal`** (30 eps) | **63.33%** (19/30 · `137.0 s`, `34.1 s`) | **43.33%** (13/30 · `371.4 s`, `178.8 s`) | **+20.00 pp** |
| **`LIBERO-10`** (30 eps) | **33.33%** (10/30 · `218.5 s`, `54.9 s`) | **16.67%** (5/30 · `554.0 s`, `256.1 s`) | **+16.67 pp** |
| **`Overall (4 Suites)`** (120 eps) | **49.17%** (59/120, `±5.77pp` · `194.9 s`, `42.5 s`) | **36.67%** (44/120, `±9.46pp` · `468.8 s`, `205.2 s`) | **+12.50 pp** |

<details>
<summary>B300 LIBERO-Dynamic 120-Episode Baseline Breakdown (by Speed and Suite)</summary>

- **By Speed**: `0.03 m/s` → `SR@600` 7.50% (3/40), `SR@1000` 20.00% (8/40), `SR@2000` 27.50% (11/40); `0.06 m/s` → 5.00% / 7.50% / 30.00%; `0.09 m/s` → 10.00% / 20.00% / 35.00%.
- **By Suite (`SR@600 / SR@1000 / SR@2000`)**: `libero_spatial` 13.33% / 26.67% / 46.67% (14/30); `libero_object` 0.00% / 16.67% / 40.00% (12/30); `libero_goal` 16.67% / 20.00% / 33.33% (10/30); `libero_10` 0.00% / 0.00% / 3.33% (1/30).
- **Execution Telemetry**: 120/120 completed (`0` errors), mean simulated client latency `44.00 s`, mean Coder wall time `46.62 s`, mean episode wall time `224.10 s`.

</details>

---

</details>

### Pending Measurements Checklist

The following measurements are currently **`TBD`** and remain to be collected and archived under `benchmarks/results/`:

- [ ] **B300 (1-GPU) `LIBERO-Dynamic` high-speed `0.06/0.09 m/s` debounced Async & L2–L3 sweeps** (0.03 m/s 3-seed NVFP4 Lento 49.17% vs Native PEAR 36.67% verified)
- [ ] **B300 (1-GPU) 40-task standard `LIBERO` / `LIBERO-PRO` full suite** (archived JSON + summary)
- [ ] **H100 (8-GPU) real `DFlash2` checkpoint benchmark** (`incoai/Qwen3.8-27B-DFlash2` / `z-lab/Qwen3.8-27B-DFlash2`, replacing dummy draft weights)
- [ ] **A800 (8-GPU) & H100 (8-GPU) E2E `LIBERO` / `LIBERO-Dynamic` sweeps** (plus A800 3-service colocated E2E latency benchmark)
- [ ] **RTX 4090 (up to 8 GPUs)** inference microbenchmarks, co-location profile, and E2E runs
- [ ] **Domestic GPUs** backend support, inference microbenchmarks, and E2E runs
- [ ] **SGLang & Strata9 backends** comparative throughput/latency benchmarks against vLLM

---


## Documentation & Contributing

- **Bilingual Sphinx Docs**: See [`https://rlinf.github.io/RUAInfer/en/`](https://rlinf.github.io/RUAInfer/en/) (English) and [`https://rlinf.github.io/RUAInfer/zh/`](https://rlinf.github.io/RUAInfer/zh/) (简体中文), or build locally with `make -C docs html LANG=en`.
- **Contributing**: See [CONTRIBUTING.md](CONTRIBUTING.md) ([中文版](CONTRIBUTING_zh.md)) for layout checks, Ruff rules, and testing guidelines.
- **Governance**: See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [SECURITY.md](SECURITY.md), and [NOTICE](NOTICE).

## Acknowledgements & References

RUAInfer builds upon and references the following open-source projects and research efforts (also summarized in [`NOTICE`](NOTICE)):

- **[PEAR (MIT HAN Lab)](https://github.com/mit-han-lab/pear)** ([arXiv:2611.18562](https://arxiv.org/abs/2611.18562), Apache-2.0): Upstream Blackwell SM103a/SM120 persistent decode and draft-verify megakernels integrated into `ruainfer/engines/kernels/sm103_blackwell/` (see [`NOTICE`](NOTICE)).
- **[RPent](https://github.com/RLinf/RPent)**: Upstream Robot Use Agent (RUA) multi-agent architecture and `Lento` dual-loop asynchronous execution design.
- **[vLLM](https://github.com/vllm-project/vllm)** & **[SGLang](https://github.com/sgl-project/sglang)**: High-throughput PagedAttention, pooling runner, speculative serving, and structured decoding engines.
- **Strata9**: Pluggable edge-side inference runtime supported in RUAInfer's engine registry.
- **DFlash / DFlash2**, **Four-Six**, and **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)**: Upstream block-diffusion speculative drafting, adaptive NVFP4 mixed-precision quantization, and high-speed GPU attention/sampling kernels.
- **Upstream Foundation & Perception Models**: **Qwen3.8**, **Molmo 2**, **FastSAM**, **SigLIP 2**, and **SAM 3**.

## Citation

If you find RUAInfer helpful in your research or embodied deployments, please cite via [`CITATION.cff`](CITATION.cff):

```bibtex
@software{ruainfer2026,
  title  = {RUAInfer: Inference Infrastructure for Robot-Use-Agent (RUA)},
  author = {The RUAInfer Authors},
  year   = {2026},
  url    = {https://github.com/RLinf/RUAInfer}
}
```

## License

RUAInfer is released under the [Apache 2.0 License](LICENSE).
