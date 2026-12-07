<div align="center">
  <img src="assets/ruainfer_logo.png" alt="RUAInfer" width="520"/>
</div>

<div align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"></a>
  <a href="docs/source-en/index.rst"><img src="https://img.shields.io/badge/Docs-English-purple.svg" alt="English Docs"></a>
  <a href="docs/source-zh/index.rst"><img src="https://img.shields.io/badge/文档-简体中文-red.svg" alt="Chinese Docs"></a>
</div>

<div align="center">

[![English](https://img.shields.io/badge/lang-English-blue.svg)](README.md)
[![简体中文](https://img.shields.io/badge/语言-简体中文-red.svg)](README.zh-CN.md)

</div>

<h1 align="center">
  <sub>RUAInfer：面向新一代 Robot Use Agent (RUA) 多智能体系统，提供最优的具身智能推理方案</sub>
</h1>

**RUAInfer** 面向新一代 **Robot Use Agent (RUA)** 多智能体系统（如 [RPent](https://github.com/RLinf/RPent)），提供最优的具身智能推理方案。作为一套可独立部署、按角色抽象的推理引擎与轻量级客户端 SDK，它对外提供统一的多模态与角色推理协议层（支持如 OpenAI 兼容 HTTP/REST 接口、低延迟二进制 Role RPC、同机 `/dev/shm` 零拷贝传输，并可扩展 gRPC / MCP / 端侧 IPC 等接入方式），将底层多模型 GPU 推理、定制算子、量化、投机解码、媒体预处理与观测时序缓冲、以及单卡/多卡混部调度，与上层机器人控制和智能体循环彻底解耦。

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
      <sub><b>仿真对比（LIBERO-Dynamic）</b>：同步基线（无 Observer，23.2s）vs. 异步闭环（RUAInfer + Observer，15.3s）— <a href="assets/demo_sim_compare.mp4">完整 MP4</a></sub>
    </td>
  </tr>
</table>
</div>

---

## 核心特性

- **与上层 Agent 框架彻底解耦**：`ruainfer/` 代码库内零 `rpent` / `robots` 导入。RPent 或任意外部 RUA 框架均可通过多模态标准 HTTP（如 OpenAI 兼容端点）或二进制角色 RPC 接入；RUAInfer 亦可完全独立部署、压测与调用。
- **纯角色抽象（`ModelRole`）**：
  - 内置角色：`planner`、`observer`、`grounder`、`segmenter`
  - 预留扩展角色：`am_actor`（动作模型 / VLA）、`custom`
  - 协议层严格使用角色命名空间（`grounder.*`、`segmenter.*`、`am_actor.*`、`custom.*`），绝不暴露具体模型名称。
- **双编解码高速传输与统一像素坐标**：
  - 支持通用 `application/json` 与零字符串序列化开销的 `application/vnd.ruainfer.msgpack.v1` 自动协商，并在同机场景下支持 `/dev/shm` 零拷贝共享内存句柄传递图像与掩码。
  - 全栈统一像素坐标系：`point_xy = [x, y]`（即 `[col, row]`）与 `box_xyxy = [x1, y1, x2, y2]`。
- **可插拔 `RUAStack` 栈体系**：内置首个生产级推理栈 `lento`（编排 `planner` + `observer` + `grounder` + `segmenter`），并提供 [`_template`](configs/stacks/_template/stack.yaml) 模板用于接入未来新的 RUA 框架。
- **多引擎（`vLLM` / `SGLang` / `Strata9` 端侧引擎 / `PyTorch`）与分硬件优化**：
  - **8×A800 (SM80)**：纯 BF16 `vllm` TP=8 + DFlash2 / MTP3 / 分并发档位切换、`point_ngram`、`FastSAM-x + SigLIP2` CUDA Graph。
  - **8×H100 (SM90)**：Hopper SM90 定制 CUDA 算子（GDN MTP / Split-V、MNNVL AR+Norm、融合 QK-Norm/MRoPE/Gate）、BF16/FP8、DP=2×TP=4 高吞吐模式与三服务混部。
  - **1×B300 (SM103a，严格单卡)**：Four-Six NVFP4+FP8 混合精度量化、内嵌 SM103a Persistent Megakernel + DFlash2、Molmo2-NVFP4 + `point_ngram`、vLLM pooling FastSAM-x + SigLIP2（及 SAM3 兼容），并通过通用 [`mps.py`](ruainfer/orchestrator/mps.py) 实现单卡三模型 CUDA MPS 混部。

### RUA 专属推理基建能力矩阵与演进路线

与面向独立对话请求、只追平均吞吐的通用 LLM 引擎不同，RUAInfer 围绕 **Robot Use Agent (RUA) 多智能体实时物理闭环** 构建差异化 Infra 能力：

| 能力模块 | 适用角色范围 | 当前状态 | 核心说明 |
|---|---|---|---|
| **纯角色抽象与模型无关 RPC** | 全部 6 类角色 | **已实现** | `planner`、`observer`、`grounder`、`segmenter`、`am_actor`、`custom`（`grounder.*` 等统一命名空间） |
| **入口媒体流管道 (`IngressMediaPipeline`)** | `planner`, `observer`, `grounder`, `segmenter` | **已实现** | 将图像解码、缩放与 JPEG/PNG 压缩从客户端下沉至推理网关（`ruainfer/media/`），支持 `/dev/shm` 零拷贝与 SHA-256 缓存去重 |
| **会话级观测环形缓冲 (`ObservationStore`)** | 全 RUA 多智能体 | **已实现** | 同帧上传一次生成 `frame_ref`（`ruainfer://frame/<id>`）供多角色零拷贝复用，并向 Observer / VLA 提供时序滑窗 |
| **请求中止与陈旧帧丢弃 (`SessionControl`)** | `planner`, `observer`, `grounder`, `segmenter` | **已实现** | 会话级中断控制（`POST /v1/ruainfer/sessions/{id}/abort`）、`supersede_group` HTTP `409` 陈旧丢弃与在途流式主动断流 |
| **Episode 级 KV Cache 驱逐** | `planner`, `observer` | **已实现** | 支持轮末与会话末精准释放 KV（`/v1/ruainfer/evict`、`/sessions/{id}/evict`） |
| **多引擎支持、硬件算子与 CUDA MPS** | `vLLM`, `SGLang`, `Strata9`, `PyTorch` | **已实现** | SM80/SM90/SM103a 定制内核与通用 CUDA MPS（未实测引擎/卡型严格标 `TBD`） |
| **SLO 感知多智能体优先级与 GPU 抢占调度** | `am_actor` > `observer` > `grounder` > `planner` | **规划中** | 高优实时控制角色跨请求主动抢占 GPU batch slot 与显存调度 |
| **端云协同分层路由（`vLLM/SGLang` × `Strata9`）** | 全部角色 | **规划中** | 机器人端侧 `Strata9` 与云/机房节点间的自适应分流与断网本地降级 |
| **物理闭环确定性全链路遥测回放** | 全栈 | **规划中** | 以 `episode_id` / `observation_id` 为主键沉淀可复现的感知-规划-控制延迟回放 |

---

## 系统架构

<div align="center">
  <a href="assets/architecture.pdf"><img src="assets/architecture.png" alt="RUAInfer 系统架构" width="100%"/></a>
  <br/><sub>PowerPoint 导出矢量 PDF：<a href="assets/architecture.pdf"><code>assets/architecture.pdf</code></a></sub>
</div>

完整协议契约与架构说明见 [系统架构与角色接口文档](docs/source-zh/rst_source/architecture/protocol.rst) 与 [硬件配置矩阵](docs/source-zh/rst_source/hardware/index.rst)。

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
| **Planner (`Qwen3.8-27B-r32`, 1×B300)** | 无 Megakernel NVFP4+DFlash2（`219.07 ms`, `579.72 tok/s`）/ BF16 Megakernel（`240.19 ms`, `528.76 tok/s`） | **内嵌 SM103a NVFP4+FP8 Megakernel + DFlash2** | TTFT **`51.65 ms`**（双图）/ `38.37 ms`（纯文本），L1 p50 **`117.33 ms`**（**`1,082.41 tok/s`**，较无 Megakernel **`1.87×`**），长解码 **`1,196.90–1,282.71 tok/s`**，`157,012 MiB`，`100%` AST/数学一致 | [`r32_nvfp4_in_tree_megakernel.json`](benchmarks/results/b300/r32_nvfp4_in_tree_megakernel.json) |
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
| **1× B300** | `LIBERO-Dynamic`（120 局） | `RPent Async` + `--dynamic-opt` | `TBD` | `TBD` | `TBD` | `TBD` | **运行中 / `TBD`** |
| **1× B300** | 标准 `LIBERO` / `LIBERO-PRO`（40 任务） | RUAInfer + RPent | — | — | `TBD` | `TBD` | **`TBD`** |
| **8× A800** | `LIBERO` / `LIBERO-Dynamic` | RUAInfer + RPent | `TBD` | `TBD` | `TBD` | `TBD` | **`TBD`** |
| **8× H100** | `LIBERO` / `LIBERO-Dynamic` | RUAInfer + RPent | `TBD` | `TBD` | `TBD` | `TBD` | **`TBD`** |
| **RTX 4090 / 国产卡** | `LIBERO` / `LIBERO-Dynamic` | RUAInfer + RPent | `TBD` | `TBD` | `TBD` | `TBD` | **`TBD`** |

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

- [ ] **B300 (单卡) `LIBERO-Dynamic` `--dynamic-opt` 完整 120 局评测**（以及同步基线、L2/L3 与 1,800 局完整矩阵）
- [ ] **B300 (单卡) 40 任务标准 `LIBERO` / `LIBERO-PRO` 完整跑测**
- [ ] **H100 (8 卡) 真实 `DFlash2` 权重评测**（使用真实 `incoai/Qwen3.8-27B-DFlash2` 或 `z-lab/Qwen3.8-27B-DFlash2` 替换当前合成草稿权重）
- [ ] **A800 (8 卡) 与 H100 (8 卡) 端到端 `LIBERO` / `LIBERO-Dynamic` 评测**（含 A800 三服务混部端到端延迟压测）
- [ ] **RTX 4090（最多 8 卡）**推理微基准、混部配置与端到端评测
- [ ] **国产加速卡**适配后端、推理微基准与端到端评测
- [ ] **SGLang 与 Strata9 引擎后端**与 vLLM 的同条件对比评测

---

## 快速开始

### 1. 安装

安装轻量级 CPU 核心包与客户端 SDK（无需任何 GPU/CUDA 依赖）：

```bash
git clone https://github.com/RLinf/RUAInfer.git
cd RUAInfer
./ruainfer-install.sh --venv .venv
source .venv/bin/activate
```

在 GPU 服务节点上，可通过 `--extras vllm`（或 `--extras sglang`）安装推理运行时，并参考 [`scripts/env_setup/`](scripts/env_setup/) 下的硬件环境脚本（`setup_a800.sh`、`setup_h100.sh`、`setup_b300.sh`）。

### 2. 环境自检与离线量化

检查当前节点检测到的 GPU 型号、配置文件与后端状态：

```bash
ruainfer doctor
```

在 B300 单卡上部署 NVFP4 + FP8 混合精度模型前，可使用 [`scripts/quantize/`](scripts/quantize/) 导出量化权重：

```bash
ruainfer quantize --role planner --model /path/to/Qwen3.8-27B --method nvfp4 --output /path/to/Qwen3.8-27B-NVFP4
```

### 3. 启动推理栈（`lento` on A800 / H100 / B300）

一键启动 `lento` 栈的四个内置角色（`planner`、`observer`、`grounder`、`segmenter`），并通过 `GET /v1/ruainfer/manifest` 对外暴露统一发现清单：

```bash
# 1× B300（默认开启通用 CUDA MPS）
ruainfer serve --config configs/stacks/lento/b300_1gpu.yaml

# 8× H100
ruainfer serve --config configs/stacks/lento/h100_8gpu.yaml

# 8× A800
ruainfer serve --config configs/stacks/lento/a800_8gpu.yaml
```

### 4. 从 RPent 或独立 Python SDK 接入

**从 RPent 接入**（RPent 无需任何 `ruainfer` 依赖）：

```bash
# 通过 RUAInfer 清单自动发现全部角色端点：
rpent --robot libero --planner stateless --ruainfer-url http://127.0.0.1:8080

# 或混合指定任意外部 OpenAI / Role-RPC 服务地址：
rpent --robot libero --planner stateless \
  --ruainfer-url http://127.0.0.1:8080 \
  --observer-url http://127.0.0.1:18001/v1
```

**独立 Python 客户端 SDK（`RUAInferClient`）**：

```python
import numpy as np
from ruainfer.client import RUAInferClient

client = RUAInferClient.from_url("http://127.0.0.1:8080")
rgb = np.zeros((512, 512, 3), dtype=np.uint8)

ground_res = client.grounder.ground(rgb, query="the black bowl on the table")
print(ground_res.found, ground_res.point_xy)  # 统一 [x, y] 像素坐标

if ground_res.found and ground_res.point_xy is not None:
    seg_res = client.segmenter.segment(rgb, point_xy=ground_res.point_xy)
    print(len(seg_res.masks), seg_res.boxes_xyxy)
```

---

## 文档与贡献

- **中英双语文档**：见 [`docs/source-en/`](docs/source-en/index.rst)（English）与 [`docs/source-zh/`](docs/source-zh/index.rst)（简体中文），或执行 `make -C docs html LANG=zh` 本地构建。
- **参与贡献**：请阅读 [CONTRIBUTING_zh.md](CONTRIBUTING_zh.md)（[English](CONTRIBUTING.md)）了解代码规范、layout 检查与单元测试要求。
- **社区治理与安全**：请参见 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)、[SECURITY.md](SECURITY.md) 与 [NOTICE](NOTICE)。

## 致谢与参考项目

RUAInfer 的架构设计与内核优化参考、致谢并集成了以下开源项目与研究成果（完整归属清单见 [`NOTICE`](NOTICE)）：

- **[PEAR](NOTICE)**：为我们单卡 B300 (SM103a) Persistent Megakernel 持久核调度与协同草稿-验证执行提供了核心设计参考。
- **[RPent](https://github.com/RLinf/RPent)**：上层 Robot Use Agent (RUA) 多智能体框架与 `lento` 双循环异步执行架构。
- **[vLLM](https://github.com/vllm-project/vllm)** 与 **[SGLang](https://github.com/sgl-project/sglang)**：高吞吐 PagedAttention、Pooling Runner、投机解码与结构化输出服务引擎。
- **Strata9**：RUAInfer 内置接入槽位的端侧具身推理引擎目标。
- **DFlash / DFlash2**、**Four-Six** 与 **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)**：块扩散投机解码、NVFP4 自适应量化校准与高性能注意力/采样算子原语。
- **上游基础与感知模型**：**Qwen3.8**、**Molmo 2**、**FastSAM**、**SigLIP 2** 与 **SAM 3**。

## 引用

如果 RUAInfer 对你的科研工作或机器人系统部署有所帮助，欢迎参考 [`CITATION.cff`](CITATION.cff) 引用：

```bibtex
@software{ruainfer2026,
  title  = {RUAInfer: Optimal Embodied Inference Infrastructure for Multi-Agent Robot Use Agent Systems},
  author = {The RUAInfer Authors},
  year   = {2026},
  url    = {https://github.com/RLinf/RUAInfer}
}
```

## 开源协议

RUAInfer 基于 [Apache 2.0 协议](LICENSE) 开源。
