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
  <sub>RUAInfer：面向 Robot-Use-Agent (RUA) 的推理基础设施</sub>
</h1>

**RUAInfer** 是面向多智能体 **Robot-Use-Agent (RUA)** 系统（如 [RPent](https://github.com/RLinf/RPent)）打造的推理基础设施。它位于上层 RUA 智能体框架与底层通用推理引擎（如 **vLLM**、**SGLang** 以及端侧引擎 **Strata9**）之间，将机器人控制与智能体规划同底层模型服务彻底解耦，把通用推理引擎组织为面向角色、服务于实时物理闭环的统一推理底座。

<div align="center">
<table>
  <tr>
    <td align="center" width="54%">
      <a href="assets/demo_real_compare.mp4">
        <img src="assets/demo_real_compare.gif" alt="真机同步与异步闭环对比演示" width="100%"/>
      </a>
      <br/>
      <sub><b>真机对比</b>：同步基线（无 Observer，33.5s）vs. 异步闭环（RUAInfer + Observer，17.6s）— <a href="assets/demo_real_compare.mp4">完整 MP4</a></sub>
    </td>
    <td align="center" width="46%">
      <a href="assets/demo_sim_compare.mp4">
        <img src="assets/demo_sim_compare.gif" alt="仿真同步与异步闭环对比演示" width="100%"/>
      </a>
      <br/>
      <sub><b>仿真对比（LIBERO-Dynamic）</b>：Sim Sync（无 Observer，23.2s）vs. Sim RUAInfer + Observer（15.3s）— <a href="assets/demo_sim_compare.mp4">完整 MP4</a></sub>
    </td>
  </tr>
</table>
</div>

<div align="center">
  <img src="assets/RUAInfer_Lento.gif" alt="RUAInfer Lento" width="100%"/>
</div>

---

## 最新动态

- [2026/12] 🔥 **率先支持 RUA-R1 推理加速方案（8× H100，SGLang 0.5.22 + DFlash2）**：率先面向 RUA-R1 提供开箱即用的多卡推理加速预设（`configs/rua_r1/h100_8gpu_sglang_dflash2.yaml`，`TP=8`），对齐 SGLang `dflash`/`dflash2` 投机解码映射及 H100 关键优化（`fa3`、`mamba-ssm-dtype`、`extra_buffer_lazy`、NCCL NVLS），无损 BF16 解码达 **473.03 tok/s**（较 BF16 NoSpec `TP=8` 解码 **2.69×** / warm E2E **2.02×**），按需切换 FP8 Block128 可达 **590.00 tok/s**（解码 **3.35×**）。详见[硬件配置与定制算子](https://rlinf.github.io/RUAInfer/zh/rst_source/hardware/index.html)。
- [2026/12] 🔥 **集成上游 PEAR SM103a Megakernel + Four-Six NVFP4 + DFlash2（1× B300）**：将 MIT HAN Lab 开源项目 **[PEAR](https://github.com/mit-han-lab/pear)** 的 Blackwell SM103a 持久核与上游 **Four-Six** NVFP4/FP8 混合精度量化、**DFlash2** 投机解码集成进 RUAInfer 多角色 vLLM 服务栈，在单卡 B300 上实现 `Qwen3.8-27B` 双图多模态解码 **1,196.9 tok/s**（纯文本 **1,282.7 tok/s**，TTFT **51.65 ms**，较无 Megakernel 基线提速 **1.87×**，AST 100% 一致）。详见[硬件配置与定制算子](https://rlinf.github.io/RUAInfer/zh/rst_source/hardware/index.html)。
- [2026/12] 🔥 **单卡三服务通用 CUDA MPS 混部**：通过通用 MPS 编排（`ruainfer/orchestrator/mps.py`）在单张 B300 上混部 `Qwen3.8-27B`、`Molmo2-8B-NVFP4` 与 vLLM pooling 版 `FastSAM-x + SigLIP2`，将单轮联合推理耗时压缩 **36.1%**（`706.4 ms → 451.1 ms` p50），同时节省 **9.5 GiB** 显存（`184.7 → 175.2 GiB`）。详见[推理栈、引擎与 MPS](https://rlinf.github.io/RUAInfer/zh/rst_source/architecture/stacks.html)。
- [2026/12] 🔥 **低延迟感知加速（`point_ngram` 与 CUDA Graph Pooling）**：为 `Molmo2-8B` 引入 `point_ngram` 投机解码（B300 warm **60.5 ms**、H100 **91.6 ms**、A800 **145.6 ms**，坐标零漂移）；将 `FastSAM-x + SigLIP2` 接入 vLLM Pooling Runner + CUDA Graph（B300 核心 **17.7 ms** / RPC 端到端 **29.1 ms**，分别提速 **5.43× / 3.22×**；H100 **9.26 ms**；A800 **21.9 ms**）。详见[性能榜单与评测](https://rlinf.github.io/RUAInfer/zh/rst_source/benchmarks/index.html)。
- [2026/12] 🔥 **8× H100 (SM90) 定制算子与 8× A800 (SM80) DFlash2**：提供 SM90 Hopper 融合内核（GDN MTP / Split-V、MNNVL AR+Norm、融合 QK-Norm/MRoPE/Gate），多模态解码达 **522.1 tok/s**（FP8）/ **430.1 tok/s**（BF16），`DP=2×TP=4` 高并发吞吐达 **14,323.2 tok/s**；8× A800 BF16 DFlash2 (`K=7`) 达 **574.5 tok/s**（tool-call p50 **0.344 s**）。详见[硬件配置与定制算子](https://rlinf.github.io/RUAInfer/zh/rst_source/hardware/index.html)。
- [2026/12] 🔥 **RUA v3 轻量控制面与 `/dev/shm` 零拷贝数据面**：提供轻量服务发现与生命周期控制面（`GET /v1/ruainfer/manifest`、`GET /health`、`GET /v1/ruainfer/metrics`、`POST /v1/admin/shutdown`）、直连原生 OpenAI 端点、`ruainfer.connect()` Python SDK、同机 `/dev/shm` 零拷贝 `ShmMediaStore`（`file://` + `np.memmap`）以及 `msgpack` 双编解码 Role RPC。详见[服务接口与角色契约](https://rlinf.github.io/RUAInfer/zh/rst_source/architecture/protocol.html)。
- [2026/12] 🔥 **RPent-Lento × RUAInfer 3-Seed NVFP4 闭环实测**：在单卡 B300 `LIBERO-Dynamic`（`0.03 m/s`, L1, `max_steps=2000`, 每系统 3 seeds × 40 = 120 局）对比评测中，**Lento-Async**（`RUAInfer NVFP4+DFlash2`, `T=0.8`）成功率达 **49.17% (59/120, ±5.77 pp)**（`LIBERO-Object` **70.0%**，Observer 均延 **0.123 s**），显著领先 **原生 PEAR**（`Qwen3.8-27B-PEAR-NVFP4` + `DFlash2`）**36.67% (44/120, ±9.46 pp)** 达 **+12.50 pp**，单局平均耗时提速 **2.41×**（`194.9 s` vs `468.8 s`）。详见[性能榜单与实测基准](#性能榜单与实测基准)。
- [2026/12] 🔥 **首次开源发布与双语在线文档**：开源轻量 CPU 核心与 `RUAInferClient` SDK、`Lento` 全角色栈配置（A800/H100/B300）、`vLLM` / `SGLang` / `Strata9` / `PyTorch` 可插拔引擎槽位，并上线双语文档：[English](https://rlinf.github.io/RUAInfer/en/) · [简体中文](https://rlinf.github.io/RUAInfer/zh/)。

---

## 系统架构

<div align="center">
  <a href="assets/architecture.pdf"><img src="assets/architecture.png" alt="RUAInfer 系统架构" width="100%"/></a>
</div>

完整协议契约与架构说明见 [系统架构与角色接口文档](https://rlinf.github.io/RUAInfer/zh/rst_source/architecture/protocol.html) 与 [硬件配置矩阵](https://rlinf.github.io/RUAInfer/zh/rst_source/hardware/index.html)。

---

## 为什么选择 RUAInfer？

Robot-Use-Agent (RUA) 并非单轮对话助手，而是运行在严格实时延迟约束下的多智能体物理闭环系统，需要规划、异步观测、空间定位、分割与动作模型持续协同。RUAInfer 围绕四项核心理念构建：

- **推理与控制彻底解耦**：将多模型 GPU 服务、混部调度与硬件加速完全隔离在推理基础设施层，使 RPent、ROS 或任意自研机器人栈都能通过标准协议轻量接入，不侵入控制与 Agent 逻辑。
- **面向角色、与模型解耦的抽象**：以稳定的具身角色（`planner`、`observer`、`grounder`、`segmenter`、`am_actor`、`custom`）而非具体模型名定义接口，底层模型迭代升级无需改动上层业务代码。
- **为持续物理闭环原生设计**：将跨角色观测复用、低延迟二进制传输与实时请求生命周期管理作为一等推理原语，而非在通用对话引擎上做外围修补。
- **多引擎与多硬件统一底座**：通过统一编排层对接可插拔推理引擎（`vLLM`、`SGLang`、`Strata9`、`PyTorch`），让同一套 RUA 协议栈平滑覆盖端侧设备、单卡与多卡算力节点。

---

## 快速开始

### 1. 安装与准备本地模型权重

安装轻量 CPU 核心与客户端 SDK（无需 GPU / CUDA 依赖）：

```bash
git clone https://github.com/RLinf/RUAInfer.git
cd RUAInfer
./ruainfer-install.sh --venv .venv
source .venv/bin/activate
```

在 GPU 服务节点安装 `--extras vllm`（或 `--extras sglang`），用 `ruainfer doctor` 检测硬件，并将模型权重下载到本地目录（若部署 1× B300 NVFP4，可用 `scripts/quantize/` 脚本导出）：

```bash
ruainfer doctor

# 可选（1× B300）：导出本地 NVFP4 权重目录
python scripts/quantize/export_qwen38_nvfp4.py --src /path/to/models/Qwen3.8-27B-PEAR --dst /path/to/models/Qwen3.8-27B-PEAR-NVFP4
```

请在对应栈配置文件（`configs/stacks/lento/*.yaml`）中直接写清所有本地权重路径（默认严格本地加载，不做静默自动下载）。

### 2. 配置驱动一键启动 `Lento` 推理栈

单命令在 `http://127.0.0.1:8080` 拉起四个角色（`planner`、`observer`、`grounder`、`segmenter`）：

```bash
# 1× B300（默认开启 CUDA MPS）
ruainfer serve --config configs/stacks/lento/b300_1gpu.yaml

# 8× H100 / 8× A800
ruainfer serve --config configs/stacks/lento/h100_8gpu.yaml
ruainfer serve --config configs/stacks/lento/a800_8gpu.yaml
```

### 3. 接入 RPent 或构建 Tool-Calling 风格的 Robot-Use-Agent

- **接入 RPent**（RPent 无需引入任何 `ruainfer` 依赖）：

```bash
rpent --robot libero --planner stateless --ruainfer-url http://127.0.0.1:8080
```

- **构建你自己的 Robot-Use-Agent**：思路和 Computer-Use-Agent 完全一致，只是大模型通过 Function Calling 调的是感知与机械臂工具——`planner` 决定下一步调用 `locate_object`（经 RUAInfer 的 `grounder` + `segmenter` 通过 `/dev/shm` 零拷贝获取像素点与框），再调用机器人动作 `grasp` / `place` 执行物理抓取（完整可运行脚本见 [`examples/minimal_harness.py`](examples/minimal_harness.py)）：

```python
import json
from openai import OpenAI
import ruainfer

with ruainfer.connect("http://127.0.0.1:8080") as rua:
    planner = OpenAI(base_url=rua.endpoints.planner.base_url, api_key="EMPTY")
    messages = [{"role": "user", "content": "把黑碗放到白盘子上。"}]

    while not robot.is_done():
        # 1. 将当前帧写入本机 /dev/shm（VLM 读 file://，感知端走 np.memmap 零拷贝）
        ref = rua.shm.put_rgb(robot.get_camera_rgb())
        # 2. Planner 决定下一步工具调用（locate_object / grasp / place）
        msg = planner.chat.completions.create(model=rua.endpoints.planner.model_id, messages=messages, tools=ROBOT_TOOLS).choices[0].message
        tc = msg.tool_calls[0]
        args = json.loads(tc.function.arguments)

        # 3. 分发执行：视觉工具走 RUAInfer 感知模型，动作工具驱动真机/仿真机械臂
        if tc.function.name == "locate_object":
            pt = rua.endpoints.grounder.ground(ref, query=args["query"])
            seg = rua.endpoints.segmenter.segment(ref, point_xy=pt.point_xy)
            result = {"point_xy": pt.point_xy, "box_xyxy": seg.boxes_xyxy[0]}
        elif tc.function.name == "grasp":
            result = robot.grasp(args["point_xy"], args["box_xyxy"])
        elif tc.function.name == "place":
            result = robot.place(args["point_xy"])

        # 4. 将工具结果回传 Planner，进入下一轮决策
        messages += [msg, {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)}]
```

```bash
# 直接在 CPU 上跑通完整 4 步（定位 -> 抓取 -> 再定位 -> 放置）Tool-Calling 闭环：
python examples/minimal_harness.py --sim-only
```

---

## 性能榜单与实测基准

> **实测数据诚实原则**：下表及榜单中的所有数值均严格取自 [`benchmarks/results/`](benchmarks/results/) 中已归档的原始评测 JSON。尚未实测的硬件、引擎或端到端任务严格标为 **`TBD`**，详见[待补测清单](#待补测清单)。

<div align="center">
  <img src="assets/leaderboard-zh.svg" alt="RUAInfer 性能榜单" width="100%"/>
</div>

<details>
<summary>查看各硬件平台详细对比表与归档 JSON 证据</summary>

### 1. 各硬件平台推理加速实测汇总

#### 8× NVIDIA A800-SXM4-80GB (SM80, NV8, 纯 BF16, `vllm==0.28.0`)

数据来源：[`benchmarks/results/a800/`](benchmarks/results/a800/)

| 角色 / 模型 | 基线配置 | RUAInfer 优化配置 | 实测加速比 / 指标 | 归档证据 |
|---|---|---|---|---|
| **Planner (`Qwen3.8-27B`, TP=8, BF16)** | Phase-2 `MTP5`（`0.4227 s`，解码 `428.19 tok/s`） | **`a800_t2_coloc_sota` (`DFlash2 K=7`)** | Tool-call p50 **`0.3443 s`**（`-18.5%`），流式解码 **`574.48 tok/s`**（`1.34×`），平均接收长度 `7.50 tok/step`，`12/12` AST 完全一致 | [`vllm_final_a800_t2_coloc_sota_dflash2.json`](benchmarks/results/a800/vllm_final_a800_t2_coloc_sota_dflash2.json) |
| **Planner 分并发压测 (TP=8)** | `spec=none` @ `c=1`：`96.13`（多模态）/ `107.14`（纯文本）tok/s | `DFlash2` (`c=1`) / `MTP3` (`c=32`) / `none` (`c=64`) | `c=1`：**`184.48` / `240.34 tok/s`**（`1.92×` / `2.24×`）；`c=32`：**`1,300.74` / `2,410.35 tok/s`**；`c=64`：**`1,292.25` / `3,184.21 tok/s`** | [`_dflash2_low_conc_32.json`](benchmarks/results/a800/vllm_final_a800_dflash2_low_conc_32.json), [`_t4_med_conc_32.json`](benchmarks/results/a800/vllm_final_a800_t4_med_conc_32.json), [`_t4_high_conc_32.json`](benchmarks/results/a800/vllm_final_a800_t4_high_conc_32.json), [`_t4_high_conc_64.json`](benchmarks/results/a800/vllm_final_a800_t4_high_conc_64.json) |
| **Grounder (`Molmo2-8B`, GPU 6, BF16)** | `M0_vllm_json_nospec`（Cold-1 `303.88` / Warm-B2 `217.67 ms`） | **`M2_point_ngram_shm_msgpack`** | Cold-1 **`224.89 ms`**（`1.35×`），Warm-B2 **`145.58 ms`**（较 Warm-B2 `1.49×`，较 Cold-B2 `326.55 ms` 达 **`2.24×`**），坐标漂移 `0.00 px` | [`a800_molmo_ablation.json`](benchmarks/results/a800/a800_molmo_ablation.json) |
| **Segmenter (`FastSAM-x + SigLIP2`, GPU 7)** | `F0_eager_json`（E2E p50 `52.42 ms`，`1,615 MiB`） | **`F2_cg_fp16_shm_msgpack`** | E2E p50 **`21.91 ms`**（**`2.39×`**），`3,613 MiB`，IoU `1.000`，Top-1 `100%` | [`a800_fastsam_ablation.json`](benchmarks/results/a800/a800_fastsam_ablation.json) |
| **三服务混部 Preflight** | — | Qwen TP=8 + Molmo GPU 6 + FastSAM GPU 7 | **8/8 感知 + 5/5 Qwen 全部通过**（完整端到端延迟压测：`TBD`） | [`a800_3vllm_colocated_preflight.json`](benchmarks/results/a800/a800_3vllm_colocated_preflight.json) |

#### 8× NVIDIA H100 80GB HBM3 (SM90, NVLink, `vllm==0.28.0` + SM90 算子)

数据来源：[`benchmarks/results/h100/`](benchmarks/results/h100/)

| 角色 / 模型 | 基线配置 | RUAInfer 优化配置 | 实测加速比 / 指标 | 归档证据 |
|---|---|---|---|---|
| **Planner (`Qwen3.8-27B`, TP=8, 纯 BF16)** | `h100_t0_tp8_safe`（p50 `0.3223 s`，多模态解码 `366.9 tok/s`） | **`h100_t2_tp8_sota` (MTP5 + SM90 算子)** | Tool p50 **`0.2941 s`**（E2E `431.8 tok/s`），多模态解码 **`430.1 tok/s`**（峰值 `459.0`），`c=32` `4,788.4 tok/s`，AST 比特一致 | [`vllm_028_summary.json`](benchmarks/results/h100/vllm_028_summary.json) |
| **Planner (`Qwen3.8-27B`, TP=8, FP8)** | `h100_t0_tp8_safe` | **`h100_t3_tp8_fp8` (FP8 + BF16 SSM, MTP5)** | 多模态解码 **`522.1 tok/s`**（`1.42×`），E2E `437.1 tok/s` | [`vllm_028_summary.json`](benchmarks/results/h100/vllm_028_summary.json) |
| **Planner 高并发 (`DP=2×TP=4`)** | — | **`h100_t4_dp2_tp4_fp8` (FP8 + MTP1)** | `c=128`：总输出 **`14,323.2 tok/s`**（总吞吐 `17,893.9 tok/s`） | [`vllm_028_summary.json`](benchmarks/results/h100/vllm_028_summary.json) |
| **Planner `DFlash2` on H100** | — | `h100_t2_tp8_dflash2` *（仅合成/dummy 草稿权重）* | **`8.25 ms/step`**（`121.2 steps/s`，`5/5` preflight）；真实 DFlash2 权重吞吐为 **`TBD`** | [`vllm_028_summary.json`](benchmarks/results/h100/vllm_028_summary.json) |
| **Grounder (`Molmo2-8B`, GPU 6)** | `M0_molmo_safe_json_nospec`（1C-Cold `165.14` / B2-Cached `130.77 ms`） | **`M3b` (BF16 + `point_ngram` + ViT CG)** / `M4` (FP8 可选) | `M3b`：1C-Cold **`133.83 ms`** / B2-Cached **`91.64 ms`**（`1.43×`，`0 px` 漂移）；`M4` FP8：B2-Cached **`78.30 ms`**（`1.67×`） | [`perception_vllm_ablations.json`](benchmarks/results/h100/perception_vllm_ablations.json) |
| **Segmenter (`FastSAM-x + SigLIP2`, GPU 7)** | `F0_fastsam_safe_json_eager`（单目 `23.07 ms` / 双目 `36.61 ms`） | **`F1_fastsam_sota_fp16_cg`** | 单目 **`9.26 ms`**（**`2.49×`**）/ 双目 **`14.52 ms`**（**`2.52×`**），`4,230 MiB` | [`perception_vllm_ablations.json`](benchmarks/results/h100/perception_vllm_ablations.json) |
| **三服务同机混部 (`h100_all_tp8_coloc_sota`)** | — | Qwen TP=8 + Molmo GPU 6 + FastSAM GPU 7 | Qwen **`0.2938 s`**（`430.63 tok/s`），Molmo **`91.31 ms`**，FastSAM **`14.01 ms`** | [`perception_vllm_ablations.json`](benchmarks/results/h100/perception_vllm_ablations.json) |

#### 1× NVIDIA B300 (SM103a, 275 GiB HBM3e — **仅限单卡**)

数据来源：[`benchmarks/results/b300/`](benchmarks/results/b300/)

| 角色 / 模型 | 基线配置 | RUAInfer 优化配置 | 实测加速比 / 指标 | 归档证据 |
|---|---|---|---|---|
| **Planner (`Qwen3.8-27B-r32`, 1×B300)** | 无 Megakernel NVFP4+DFlash2（`219.07 ms`, `579.72 tok/s`）/ BF16 Megakernel（`240.19 ms`, `528.76 tok/s`） | **集成上游 [PEAR](https://github.com/mit-han-lab/pear) SM103a Megakernel + Four-Six NVFP4/FP8 + DFlash2** | TTFT **`51.65 ms`**（双图）/ `38.37 ms`（纯文本），L1 p50 **`117.33 ms`**（**`1,082.41 tok/s`**，较无 Megakernel **`1.87×`**），长解码 **`1,196.90–1,282.71 tok/s`**，`157,012 MiB`，`100%` AST/数学一致 | [`r32_nvfp4_in_tree_megakernel.json`](benchmarks/results/b300/r32_nvfp4_in_tree_megakernel.json) |
| **Planner 多并发 (`1×B300`, 无 Megakernel)** | — | `r32_nvfp4_conc` | `c=1`：`581.14 tok/s`，`c=4`：`639.18 tok/s`，`c=8`：**`968.95 tok/s`** | [`r32_nvfp4_conc.json`](benchmarks/results/b300/r32_nvfp4_conc.json) |
| **Grounder (`Molmo2-8B-NVFP4`, 1×B300)** | `B0_R2_JSON_Baseline`（Cold-1 `149.90` / B2-Cold `169.69 ms`） | **`P0` (NVFP4 + `point_ngram`)** / `B2` (`msgpack`) | Single-Warm **`60.47 ms`**（Prewarm `47.39 ms`、Batch2-Warm `73.59 ms`）/ Cold-1 **`123.08 ms`**（`27,902–44,450 MiB`） | [`p0_molmo_ablation.json`](benchmarks/results/b300/p0_molmo_ablation.json), [`round3_molmo_ablation.json`](benchmarks/results/b300/round3_molmo_ablation.json) |
| **Segmenter (`FastSAM-x + SigLIP2`, vLLM pooling)** | `F0_Legacy_InProcess`（均值 `95.55 ms` / p50 `95.79 ms`, `2,450 MiB`） | **`F1_vLLM_Parity`** / **`F3_vLLM_RPC_E2E`** | `F1`：均值 **`17.60 ms`** / p50 `17.73 ms`（**`5.43×`**）；`F3` RPC E2E：均值 **`29.63 ms`** / p50 `29.09 ms`（**`3.22×`**），`4,142 MiB` | [`fastsam_vllm_ablation.json`](benchmarks/results/b300/fastsam_vllm_ablation.json) |
| **Segmenter (`SAM3`, vLLM CG + Pair16 + msgpack)** | `A0_R2_JSON_B1_BF16`（2×7 `146.86 ms` / 点分割 `25.22 ms`） | **`A2_SAM1_SAM2_Msgpack_B2_BF16`** | 2×7 **`106.21 ms`** / 点分割 **`11.81 ms`**（`9,962 MiB`，IoU `0.99959`） | [`round3_sam3_ablation.json`](benchmarks/results/b300/round3_sam3_ablation.json) |
| **单卡三服务 CUDA MPS 混部 (2-Task LIBERO)** | `Legacy_Baseline` (`SAM3`, p50 `701.27 ms`, `184.7 GiB`) / `P0` (`SAM3`, p50 `499.52 ms`, `181.4 GiB`) | **`FastSAM_vLLM_3vLLM_MPS_Lazy`**（3×`VLLM::EngineCore` + CUDA MPS） | 单轮合成 p50 **`451.10 ms`**（Qwen `343.69 ms`、Molmo `74.06 ms`、FastSAM `33.36 ms`），总显存 **`175,170 MiB`**（`175.2 GiB`：较 `P0` SAM3 `181.4 GiB` 省 `6.25 GiB`，较 `Legacy_Baseline` 省 `9.55 GiB`） | [`fastsam_vllm_libero_e2e.json`](benchmarks/results/b300/fastsam_vllm_libero_e2e.json), [`p0_libero_e2e_ablation.json`](benchmarks/results/b300/p0_libero_e2e_ablation.json) |

#### 其他硬件与引擎

| 平台 / 引擎 | 状态 | 说明 |
|---|---|---|
| **RTX 4090 (SM89, 最多 8 卡)** | **`TBD`** | 已预留配置模板 [`configs/hardware/rtx4090.yaml`](configs/hardware/rtx4090.yaml)，尚未实测。 |
| **国产加速卡（昇腾 / DCU / 沐曦等）** | **`TBD`** | 已预留配置模板 [`configs/hardware/domestic.yaml`](configs/hardware/domestic.yaml)，后端与评测待补齐。 |
| **SGLang 引擎后端** | **`TBD`** | 已提供可插拔 [`SGLangEngineBackend`](ruainfer/engines/sglang/backend.py) 槽位，尚未与 vLLM 开展对比评测。 |
| **Strata9 端侧推理引擎** | **`TBD`** | 已提供可插拔 [`Strata9EngineBackend`](ruainfer/engines/strata9/backend.py) 槽位，面向端侧/边缘部署，尚未实测对比。 |

---

### 2. 端到端 LIBERO / LIBERO-Dynamic 评测结果

数据来源：[`benchmarks/results/e2e/libero_dynamic_b300_baseline_120_summary.json`](benchmarks/results/e2e/libero_dynamic_b300_baseline_120_summary.json)

| 硬件平台 | 评测基准 | 运行配置 | `SR@600` (严格步数) | `SR@1000` | `SR@2000` (扩展步数) | Observer 平均延迟 | 状态 |
|---|---|---|---:|---:|---:|---:|---|
| **1× B300** | `LIBERO-Dynamic`（40 任务 × L1 × traj00 × `{0.03, 0.06, 0.09 m/s}`，120 局） | `RPent Async @ 69a070b` 串行基线（`max_steps=2000`） | **7.50%** (9/120) | **15.83%** (19/120) | **30.83%** (37/120) | `0.1724 s`（`54,428` 次调用，`0` 错误） | **已验证** |
| **1× B300** | `LIBERO-Dynamic`（`0.03 m/s`, L1, 3 seeds × 40 = 120 局） | **`Lento-Async`**（`RPent-Lento × RUAInfer NVFP4+DFlash2`, `T=0.8`） | — | — | **49.17%** (59/120, ±5.77pp) | `0.123 s`（`60,879` 次，`0` 错误） | **已验证**（[汇总](benchmarks/results/e2e/libero_dynamic_b300_lento_vs_pear_nvfp4_3seeds_003_summary.json)） |
| **1× B300** | `LIBERO-Dynamic`（`0.03 m/s`, L1, 3 seeds × 40 = 120 局） | **`PEAR-Native`**（`Qwen3.8-27B-PEAR-NVFP4` + `DFlash2`） | — | — | **36.67%** (44/120, ±9.46pp) | — | **已验证**（[汇总](benchmarks/results/e2e/libero_dynamic_b300_lento_vs_pear_nvfp4_3seeds_003_summary.json)） |
| **1× B300** | 标准 `LIBERO` / `LIBERO-PRO`（40 任务） | RUAInfer + RPent | — | — | `TBD` | `TBD` | **`TBD`** |
| **8× A800** | `LIBERO` / `LIBERO-Dynamic` | RUAInfer + RPent | `TBD` | `TBD` | `TBD` | `TBD` | **`TBD`** |
| **8× H100** | `LIBERO` / `LIBERO-Dynamic` | RUAInfer + RPent | `TBD` | `TBD` | `TBD` | `TBD` | **`TBD`** |
| **RTX 4090 / 国产卡** | `LIBERO` / `LIBERO-Dynamic` | RUAInfer + RPent | `TBD` | `TBD` | `TBD` | `TBD` | **`TBD`** |



#### `LIBERO-Dynamic` (`0.03 m/s`, L1, 3 Seeds × 40 = 120 局, NVFP4) 分任务套件对比：`Lento` vs. `PEAR-Native`

数据来源：[`libero_dynamic_b300_lento_vs_pear_nvfp4_3seeds_003_summary.json`](benchmarks/results/e2e/libero_dynamic_b300_lento_vs_pear_nvfp4_3seeds_003_summary.json)

| 任务套件 (Suite) | `Lento` 成功率 (平均 Wall, Sim Lat) | `PEAR-Native` 成功率 (平均 Wall, Sim Lat) | 差值 (`Lento − PEAR`) |
|---|---:|---:|---:|
| **`LIBERO-Spatial`** (30 局) | **30.00%** (9/30 · `282.0 s`, `50.3 s`) | **40.00%** (12/30 · `547.8 s`, `199.8 s`) | **−10.00 pp** |
| **`LIBERO-Object`** (30 局) | **70.00%** (21/30 · `142.2 s`, `30.5 s`) | **46.67%** (14/30 · `402.0 s`, `186.3 s`) | **+23.33 pp** |
| **`LIBERO-Goal`** (30 局) | **63.33%** (19/30 · `137.0 s`, `34.1 s`) | **43.33%** (13/30 · `371.4 s`, `178.8 s`) | **+20.00 pp** |
| **`LIBERO-10`** (30 局) | **33.33%** (10/30 · `218.5 s`, `54.9 s`) | **16.67%** (5/30 · `554.0 s`, `256.1 s`) | **+16.67 pp** |
| **`Overall (4 Suites)`** (120 局) | **49.17%** (59/120, `±5.77pp` · `194.9 s`, `42.5 s`) | **36.67%** (44/120, `±9.46pp` · `468.8 s`, `205.2 s`) | **+12.50 pp** |

<details>
<summary>B300 LIBERO-Dynamic 120 局基线明细（按扰动速度与任务集拆分）</summary>

- **按扰动速度**：`0.03 m/s` → `SR@600` 7.50% (3/40)，`SR@1000` 20.00% (8/40)，`SR@2000` 27.50% (11/40)；`0.06 m/s` → 5.00% / 7.50% / 30.00%；`0.09 m/s` → 10.00% / 20.00% / 35.00%。
- **按任务集（`SR@600 / SR@1000 / SR@2000`）**：`libero_spatial` 13.33% / 26.67% / 46.67% (14/30)；`libero_object` 0.00% / 16.67% / 40.00% (12/30)；`libero_goal` 16.67% / 20.00% / 33.33% (10/30)；`libero_10` 0.00% / 0.00% / 3.33% (1/30)。
- **执行遥测**：120/120 正常完成（`0` 错误），单局模拟客户端延迟均值 `44.00 s`，Coder 耗时均值 `46.62 s`，单局总壁钟耗时均值 `224.10 s`。

</details>

---

</details>

### 待补测清单

以下评测项目前为 **`TBD`**，有待后续实测并归档至 `benchmarks/results/`：

- [ ] **B300 (单卡) `LIBERO-Dynamic` 高速 `0.06/0.09 m/s` Observer 防抖与 L2/L3 扩展评测**（`0.03 m/s` 3-seed NVFP4 Lento 49.17% vs 原生 PEAR 36.67% 已验证）
- [ ] **B300 (单卡) 40 任务标准 `LIBERO` / `LIBERO-PRO` 完整跑测**
- [ ] **H100 (8 卡) 真实 `DFlash2` 权重评测**（使用真实 `incoai/Qwen3.8-27B-DFlash2` 或 `z-lab/Qwen3.8-27B-DFlash2` 替换当前合成草稿权重）
- [ ] **A800 (8 卡) 与 H100 (8 卡) 端到端 `LIBERO` / `LIBERO-Dynamic` 评测**（含 A800 三服务混部端到端延迟压测）
- [ ] **RTX 4090（最多 8 卡）**推理微基准、混部配置与端到端评测
- [ ] **国产加速卡**适配后端、推理微基准与端到端评测
- [ ] **SGLang 与 Strata9 引擎后端**与 vLLM 的同条件对比评测

---


## 文档与贡献

- **中英双语文档**：见 [`https://rlinf.github.io/RUAInfer/en/`](https://rlinf.github.io/RUAInfer/en/)（English）与 [`https://rlinf.github.io/RUAInfer/zh/`](https://rlinf.github.io/RUAInfer/zh/)（简体中文），或执行 `make -C docs html LANG=zh` 本地构建。
- **参与贡献**：请阅读 [CONTRIBUTING_zh.md](CONTRIBUTING_zh.md)（[English](CONTRIBUTING.md)）了解代码规范、layout 检查与单元测试要求。
- **社区治理与安全**：请参见 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)、[SECURITY.md](SECURITY.md) 与 [NOTICE](NOTICE)。

## 致谢与参考项目

RUAInfer 的架构设计与内核优化参考、致谢并集成了以下开源项目与研究成果（完整归属清单见 [`NOTICE`](NOTICE)）：

- **[PEAR (MIT HAN Lab)](https://github.com/mit-han-lab/pear)**（[arXiv:2611.18562](https://arxiv.org/abs/2611.18562)，Apache-2.0）：提供 `ruainfer/engines/kernels/sm103_blackwell/` 所集成的上游 Blackwell SM103a/SM120 持久核与草稿-验证核（完整归属见 [`NOTICE`](NOTICE)）。
- **[RPent](https://github.com/RLinf/RPent)**：上层 Robot Use Agent (RUA) 多智能体框架与 `Lento` 双循环异步执行架构。
- **[vLLM](https://github.com/vllm-project/vllm)** 与 **[SGLang](https://github.com/sgl-project/sglang)**：高吞吐 PagedAttention、Pooling Runner、投机解码与结构化输出服务引擎。
- **Strata9**：RUAInfer 内置接入槽位的端侧推理引擎目标。
- **DFlash / DFlash2**、**Four-Six** 与 **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)**：块扩散投机解码、NVFP4 自适应量化校准与高性能注意力/采样算子原语。
- **上游基础与感知模型**：**Qwen3.8**、**Molmo 2**、**FastSAM**、**SigLIP 2** 与 **SAM 3**。

## 引用

如果 RUAInfer 对你的科研工作或机器人系统部署有所帮助，欢迎参考 [`CITATION.cff`](CITATION.cff) 引用：

```bibtex
@software{ruainfer2026,
  title  = {RUAInfer: Inference Infrastructure for Robot-Use-Agent (RUA)},
  author = {The RUAInfer Authors},
  year   = {2026},
  url    = {https://github.com/RLinf/RUAInfer}
}
```

## 开源协议

RUAInfer 基于 [Apache 2.0 协议](LICENSE) 开源。
