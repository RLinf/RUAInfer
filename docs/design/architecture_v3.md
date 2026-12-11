# RUAInfer 架构 v3：设计规范与重构方案

> [!NOTE]
> 本文档描述 RUAInfer 的目标架构（v3）：第一阶段聚焦**单机多进程推理服务**（单卡 MPS 共置或单机多卡），通过统一端点抽象与本机 `/dev/shm` 零拷贝数据面，向上层 harness（如 RPent 或自定义 agent）暴露标准化的推理端点。端云模型协同与跨机部署归入 Roadmap。

---

## 1. 概念模型：只保留 4 个核心概念

| 概念 | 一句话定义 | 例子 |
|---|---|---|
| **Role（角色）** | harness **要什么能力**，是一份 API 契约，和部署无关 | `planner`、`observer`（OpenAI Chat API）；`grounder`（ground/verify）；`segmenter`（segment/perceive） |
| **Endpoint（端点）** | **一个模型 + 一种 API + 一个地址**，是部署和管理的基本单元 | `qwen27b` @ `http://127.0.0.1:33710`，提供 OpenAI API |
| **Process（进程）** | 端点背后的实现细节：一个端点对应一个独立的进程组（TP>1 时包含其派生 worker 子进程） | — |
| **Binding（绑定）** | role 到 endpoint 的映射 | `planner → qwen27b`，`observer → qwen27b` |

**规则：1 个 Endpoint = 1 个模型 = 1 种 API = 1 个进程组。** 去掉“实例”概念；需要多个同类能力（例如同时用两个分割模型）时，声明多个端点并绑定到带后缀的 role 名即可。每个端点支持单独指定 `python` 解释器路径，以支持不同模型使用异构虚拟环境。

```yaml
endpoints:
  qwen27b:
    api: openai
    backend: vllm
    python: /opt/envs/vllm/bin/python
    model: /models/Qwen3.8-27B-NVFP4
    gpus: [0, 1, 2, 3]
    tp: 4
    gpu_memory_utilization: 0.45
    speculative: { method: dflash2, draft_model: /models/Qwen3.8-27B-DFlash2, num_tokens: 7 }
    quantization: { method: modelopt_mixed, kv_cache_dtype: bfloat16 }
    plugins: [blackwell_megakernel]    # 可选优化插件：显式开启，启动时自检
    args:                              # 原样透传给底层服务 CLI：key → --key
      mamba_cache_mode: align
      tool_call_parser: qwen3_coder
      reasoning_parser: qwen3

  qwen8b:
    api: openai
    backend: vllm
    model: /models/Qwen3.8-8B
    gpus: [4]

  molmo:
    api: grounder
    adapter: molmo
    runtime: vllm
    model: /models/Molmo2-8B-NVFP4
    gpus: [5]
    gpu_memory_utilization: 0.16
    speculative: { method: point_ngram, num_tokens: 7 }
    options: { max_crops: 6 }          # 由 MolmoAdapter.Options 严格校验

  fastseg:
    api: segmenter
    adapter: fast_perception
    runtime: torch
    model: FastSAM-x+SigLIP2
    gpus: [6]
    options:
      detector_checkpoint: /models/FastSAM-x.pt
      matcher_checkpoint: /models/siglip2-base-patch16-224

  sam3:
    api: segmenter
    adapter: sam3
    runtime: torch
    model: /models/sam3.pt
    gpus: [6]

roles:
  planner: qwen27b
  observer: qwen27b                    # 与 planner 绑定同一端点：自动共享 prefix/KV cache
  # observer: qwen8b                   # 切换为独立模型或算力隔离：只需改这一行
  grounder: molmo
  segmenter: fastseg
  segmenter.sam3: sam3                 # 带后缀区分同角色下的不同变体
```

### planner 与 observer 可以同模型，也可以不同模型

- **同一模型**：两个 role 绑定同一个端点，共用一个 vLLM 引擎进程，共享显存与 prefix/KV cache。
- **不同模型或需要算力隔离**：绑定两个不同的端点即可，配置只改一行，无需 `shared_endpoint_with` 等补丁。

---

## 2. 端点的两种执行形态（Option B）

第一阶段统一管理本机所有托管端点，按 API 形态分为两类执行方式：

```mermaid
flowchart LR
  subgraph M1["1. 原生 OpenAI 服务端点 (api: openai)"]
    VLLM["vLLM / SGLang 原生进程<br/>(独立进程组 start_new_session=True)"]
  end
  subgraph M2["2. RUAInfer 角色端点进程 (api: grounder / segmenter / ...)"]
    FE["Typed RPC Frontend"] --> AD["ModelAdapter + Runtime<br/>(vLLM AsyncLLM / PyTorch)"]
  end
```

1. **`api: openai`（`backend: vllm | sglang`）—— 原生进程监督（方案 B）**：
   - RUAInfer 直接拉起引擎原生服务（如 `vllm.entrypoints.openai.api_server`、`sglang.launch_server`），置于独立进程组（`start_new_session=True`）中托管，并默认配置 `--allowed-local-media-path /dev/shm/ruainfer/media` 以直接读取共享内存图像文件。
   - 保持对上游推理引擎零侵入，升级稳定。
   - 启用如 `blackwell_megakernel` 等插件时，由插件负责注入 `--worker-extension-cls` 与 `--override-generation-config`（清掉 checkpoint 默认的 `top_k` / penalty 等不兼容项），保证客户端直连也能稳定命中 SM103a `SpecSampler`，不再需要额外的 HTTP 代理。
2. **`api: grounder | segmenter | am_actor | custom` —— RUAInfer 角色端点进程**：
   - 感知/控制类 API 需要 RUAInfer 承担前后处理（如 Molmo 的 prompt 模板与坐标解码、FastSAM+SigLIP 流水线、mask 编码等），由 RUAInfer 启动统一的 Role Worker 进程，托管 `Typed RPC Frontend + ModelAdapter + Runtime`（进程内 `vllm.AsyncLLM` 或 `torch`）。

---

## 3. 配置校验与硬件插件（去掉 `HardwareProfile`）

- **严格校验**：配置加载使用 Pydantic v2 并开启 `extra="forbid"`，拼写错误或已废弃的配置键在启动前直接报错，杜绝静默忽略。
- **不做旧配置兼容与迁移工具**：v3 直接替换旧配置格式。
- **删掉 `HardwareProfile` 抽象**：用户自行决定目标卡与加速方案；RUAInfer 不再维护 `_arch_family()`、按架构写的校验树、`configs/hardware/*.yaml` 和 `hardware/profiles.py`。
  - 取而代之的是：
    1. `examples/configs/` 提供经过验证的开箱即用示例（如 B300 / H100 / A800）；
    2. **可选内核插件（`plugins: [...]`）**：例如 `blackwell_megakernel`、`hopper_fused`、`molmo_point_ngram`。插件只在显式配置时生效，职责仅限“启动前自检（不满足条件则明确报错）+ 注入 CLI/env/worker_extension”。
  - 多平台、多模型的 kernel 优化在 roadmap 中持续以插件方式扩展。

### 3.1 `lento` 的定位：纯 YAML 拓扑配方（Preset）

RUAInfer 核心代码库对上层具体具身框架（如 `lento` / `rpent`）保持 **零耦合、零硬编码**：
- **删掉 `ruainfer/stacks/`（包括 `LentoStack` / `StackRegistry`）**：Python 代码中不再出现 `"lento"` 默认栈名、专用 stack 类或 role 特判；`role_worker` 仅按配置文件声明的 `adapter` + `role` 启动。
- **YAML Preset 形态**：`lento` 在 RUAInfer 中仅作为官方验证的多角色拓扑配方存在，统一放在 `configs/lento/` 下：
  - `configs/lento/b300_1gpu.yaml`（单卡共享显存，`name: lento`，启用 `blackwell_megakernel` / `molmo_point_ngram` 等按需插件）
  - `configs/lento/h100_8gpu.yaml`
  - `configs/lento/a800_8gpu.yaml`
- 每个 preset 声明标准 `endpoints` 与 `roles` 映射（例如 `planner`、`observer`、`grounder`、`segmenter`），与任何用户自定义 YAML 走完全相同的 Pydantic v2 解析与调度路径。
- **一键使用**：`ruainfer serve -c configs/lento/b300_1gpu.yaml`；任何其他任务/机器人系统复制一份 YAML 即可拥有同等一等公民支持。

---

## 4. 轻量本地网关与直连数据面

网关（Gateway）定位为**轻量本地注册表 + 控制面**，**不代理任何数据流量，也不提供 HTTP 媒体中转服务**：

```mermaid
flowchart LR
  H["Harness（RPent 或任意 Agent）"] -->|"1. GET /v1/ruainfer/manifest"| GW["RUAInfer Gateway<br/>manifest / health / admin shutdown"]
  H -->|"2. 直连推理 + /dev/shm 零拷贝"| E1["qwen27b (vLLM OpenAI)"]
  H -->|"2. 直连推理 + /dev/shm mmap"| E2["molmo (Grounder RPC)"]
  H -->|"2. 直连推理 + /dev/shm mmap"| E3["fastseg (Segmenter RPC)"]
```

- **单机一键启动**：`ruainfer serve stack.yaml` 在本机按配置拉起所有端点并启动轻量网关，仅暴露：
  - `GET /v1/ruainfer/manifest`（端点发现）
  - `GET /health`（栈级健康检查）
  - `POST /v1/admin/shutdown`（一键终止控制面）
- **Harness SDK**：`rua = ruainfer.connect("http://127.0.0.1:8080")`
  - `rua.endpoints.planner.base_url`（直接交给 OpenAI SDK 或任意 harness）
  - `rua.endpoints.grounder.ground(img, "red cup")`
  - `rua.endpoints["segmenter.sam3"].segment(img, text_prompt="bowl")`
  - `rua.stop()`（触发控制面终止托管服务）
- **端云组合与跨机端点注册**（`--register`、外部云端 URL 接入等）归入 Roadmap，不在第一阶段引入。

### 4.1 CLI 与 Python SDK 使用规范

#### CLI 唯一入口：`ruainfer`

收口为单一命令 `ruainfer`，仅保留 **4 个子命令**：`serve`、`stop`、`status`、`doctor`。
- **明确移除**：`ruainfer bench`、`ruainfer quantize` 以及所有 `ruainfer-*` 独立脚本别名（压测与量化工具不属于运行时核心 CLI）。

| 子命令 | 用途 | 常用参数 |
| --- | --- | --- |
| `ruainfer serve` | 按 YAML 启动全套 endpoint + gateway 控制面 | `-c / --config <yaml>`（必填），`--name <stack>`（覆盖配置 `name`），`--host` / `--port`（Gateway 绑定），`--log-dir`、`--timeout <sec>`、`-d / --detach`（后台运行并在就绪后返回），`--dry-run`（仅打印 `DeploymentPlan` 与检查插件/端口，不拉起进程） |
| `ruainfer stop` | 一键终止整套推理进程组及 MPS/shm 状态 | `--name <stack>` 或 `--gateway <url>` 或 `--all`；`--timeout <sec>`（SIGTERM 后等待时间再 SIGKILL）；`--force` |
| `ruainfer status` | 查看已持久化 stack 与各 endpoint 健康状态、PID/PGID、端口 | `--name <stack>` 或 `--gateway <url>` 或 `--all`；`--json` |
| `ruainfer doctor` | 环境自检（Python/CUDA/PyTorch/vLLM/SGLang/`/dev/shm`/端口与权限） | `--config <yaml>`（可选，连带验证指定配置的插件前置条件）；`--json` |

#### 运行态持久化与一键终止机制

- `ruainfer serve` 启动后将运行元数据原子写入 `~/.cache/ruainfer/stacks/<name>.json`（含 Gateway 地址、各 endpoint 的 `pid`、`pgid`、`/proc/<pid>/stat` `start_ticks`、命令行标记、日志目录及按需启动的 MPS 信息）。
- `ruainfer stop` 优先通过 `POST /v1/admin/shutdown`（或直接读取 state file 执行进程组逆序清理）：校验 `pgid + start_ticks + cmdline` 归属后先发 `SIGTERM`，轮询退出，超时后补 `SIGKILL` 整组（`os.killpg`），彻底杜绝 `VLLM::EngineCore` 等子进程残留；最后清理对应 `/dev/shm/ruainfer/...` arena 与 state file。

#### Python SDK 典型用法

```python
import ruainfer

# 1. 连接本地控制面，获取按 role 解析后的轻量代理对象（不做推理数据转发）
with ruainfer.connect("http://127.0.0.1:8080") as rua:
    # 2. VLM / LLM 角色：直接拿原生 vLLM/SGLang base_url 交给 OpenAI SDK（支持 async cancel 中断生成）
    planner_url = rua.endpoints.planner.base_url
    observer_url = rua.endpoints.observer.base_url

    # 3. 同机零拷贝共享内存：写入一帧到 /dev/shm，同时喂给 VLM 与感知端
    ref = rua.shm.put_rgb(rgb_uint8)  # file:///dev/shm/ruainfer/media/<sha256>.png + mmap .npy ref
    # - VLM user message: {"type": "image_url", "image_url": {"url": ref.file_url}}
    # - Perception RPC:   zero-copy mmap
    boxes = rua.endpoints.grounder.ground(ref, "red cup")
    masks = rua.endpoints["segmenter.sam3"].segment(ref, text_prompt="bowl")

    # 4. 可选：任务彻底结束时通过 SDK 一键关停整套托管服务
    # rua.stop()
```

---

## 5. 请求中断 vs 生命周期管理

- **单次请求中断（Harness 触发）**：
  - 在方案 B 下，harness 需要中断正在生成的 planner 请求时，直接关闭流式 HTTP 连接（client disconnect）。vLLM 原生 OpenAI server 检测到连接断开后会立即中止 GPU 推理计算，而**已计算完成的 prefix KV blocks 会保留在 vLLM 的 LRU prefix cache 中**，下一轮重新规划只要前缀一致即可复用（不需要重启进程）。
  - 进程外 `/v1/abort` 接口仅作为未来可选增强，第一阶段不强求。
  - 过期请求丢弃（supersede/seq）属于上层 harness 策略，可在 client SDK 提供可选辅助工具，不放在服务端。
- **任务/会话级资源清理**：
  - `session` 级清理负责释放本机 `/dev/shm` 中该 session 写入的帧共享内存，不再承诺对 vLLM 做按 session 粒度的 KV cache 定向删除（vLLM prefix cache 为全局 LRU 管理；若需要彻底隔离或基准测试清零，可使用端点级全局 `reset_prefix_cache`）。
- **人类一键终止（`ruainfer stop` / `POST /v1/admin/shutdown`）**：见第 10 节。

---

## 6. 多角色数据共享与 KV 共享

第一阶段暂不做端云协同，数据面聚焦单机核心加速路径：

| 拓扑 | 可共享内容 | 机制 | 阶段 |
|---|---|---|---|
| **同一端点**（`planner` + `observer` 同模型） | prefix/KV cache、多模态 encoder cache | vLLM 自动 prefix caching，配合 `multi_modal_uuids` 做图片去重 | 第一阶段 |
| **同机多进程**（核心加速路径：单卡 MPS 或单机多卡） | 原始帧 / 图像 / mask 数据 | 走本机 `/dev/shm` 共享内存：帧按内容哈希写入 `/dev/shm/ruainfer/media/<sha256>.<ext>`，本地 vLLM 通过 `--allowed-local-media-path` 直接读取 `file:///dev/shm/ruainfer/media/<sha256>.<ext>`；本地感知端点直接 `mmap` 读取（RPC 响应大数组同样走 shm arena，同时保留普通内联直传），**0 拷贝、0 网络跳数** | 第一阶段 |
| **跨机 / 端云协同** | 原始帧 / 图像数据 | 端云模型协同与跨机部署能力（直传或媒体中继） | Roadmap |
| **同机同卡** | GPU tensor（解码图像、视觉特征） | CUDA IPC handle | Roadmap |
| **同机不同卡** | GPU tensor / KV | NVLink P2P（CUDA IPC / NCCL） | Roadmap |
| **同模型、不同引擎** | KV blocks | vLLM KV connector（LMCache / NIXL / Mooncake） | Roadmap |
| **不同模型** | 无法共享 KV（权重不同），仅共享输入数据 | — | — |

---

## 7. 收敛后的 RUAInfer 包结构

```text
ruainfer/
  config/         # Pydantic v2 严格配置：endpoints + roles（extra="forbid"，不做旧格式兼容）
  protocol/       # 各 API 规范 schema + codec（msgpack + shm）
  endpoint/       # 端点运行时：native_server (vLLM/SGLang 监督) + role_worker (Typed RPC + Adapter)
  adapters/       # 感知模型前后处理：molmo/ sam3/ fast_perception/
  plugins/        # 可选优化插件：blackwell_megakernel、hopper_fused、molmo_point_ngram …
  media/          # 本机 /dev/shm 共享内存媒体层（file:// 本地文件句柄 + mmap ndarray arena，无 HTTP 媒体服务）
  gateway/        # 轻量本地注册表（manifest + /health + /v1/admin/shutdown 控制面）
  launcher/       # DeploymentPlan（纯函数）+ 本地进程组生命周期管理 + state file 持久化
  client/         # ruainfer.connect() → endpoints.planner / grounder / segmenter / stop()
  cli/            # 唯一入口 ruainfer：serve / stop / status / doctor
configs/
  lento/          # 官方 lento 多角色 YAML preset（b300_1gpu / h100_8gpu / a800_8gpu）
kernels/          # vendored 内核代码（按 sm90 / sm103 / sm120 隔离），仅通过 plugins 接入
examples/         # 通用单卡/多卡示例配置 + minimal_harness.py（兼作 E2E 验收）
```

**明确删除**：`hardware/`（`HardwareProfile` 与按架构分支校验树）、`stacks/`（`LentoStack` 硬编码）、硬编码 `ModelRole` 分支、`shared_endpoint_with`、各 engine backend 中重复的 env 构建逻辑、服务端 `SessionControlManager` supersede 状态机、无效的空 `evict` stub。

---

## 8. PR 计划（仅限 RUAInfer 仓库）

每个 PR 从最新 `main` 切出独立分支，满足全量 CI 检查（`layout`、`ruff`、`pytest`、`sphinx-build`），并通过干跑（dry-run）golden test 及 `B300 (GPU 2)` 实机验收（如涉及启动/推理路径）。

| PR | 分支 | 内容 |
|---|---|---|
| **#0 RFC** | `refactor/0-rfc` | 本架构设计文档（`docs/design/architecture_v3.md`） |
| **#1 清理与一键终止** | `refactor/1-hygiene-and-stop` | 测试与 CI 整理；清理死代码与遗留命名；修复 `PerceiveFrame` 重复序列化；修复 `supervisor.py` 进程组终止、`is_owned_process` 校验与 state file 持久化，实现可靠的一键 `ruainfer stop` 与 `POST /v1/admin/shutdown` |
| **#2 配置** | `refactor/2-config` | `endpoints` + `roles` Pydantic 严格配置（删 `HardwareProfile` / `LentoStack`）；纯函数 `DeploymentPlan` 与 dry-run golden test；`examples/configs/`（B300/H100/A800） |
| **#3 端点与插件** | `refactor/3-endpoints-and-plugins` | 统一 native OpenAI 进程监督与 Role Worker；通用 CLI flag 渲染器；可选 kernel 插件机制（`blackwell_megakernel`、`hopper_fused`、`molmo_point_ngram`）；隔离 `kernels/` 目录 |
| **#4 网关与客户端** | `refactor/4-gateway-and-client` | 轻量本地网关（`manifest`、`/health`、`/v1/admin/shutdown`）与 `ruainfer.connect().endpoints.*` SDK |
| **#5 `/dev/shm` 媒体层** | `refactor/5-shm-media` | 同机 `/dev/shm` 零拷贝媒体层（本地 vLLM `--allowed-local-media-path` + `file:///dev/shm/...` 直读，本地感知端点直接 `mmap`，session 释放清理） |
| **#6 适配器与 E2E** | `refactor/6-adapters-and-e2e` | 拆分 `molmo/` 与 `perception/` adapters；`examples/minimal_harness.py` 全链路实机 E2E 验收 |

**Roadmap（后续演进）**：端云模型协同与跨机部署（外部端点接入、跨机自注册）；CUDA IPC / KV connector 跨进程共享；多平台多模型 kernel 插件；边缘推理 backend；`planner`/`observer` 共用引擎时的优先级调度（priority scheduling）。

---

## 9. 决策记录（2026-12-10）

| # | 问题 | 结论 |
|---|---|---|
| 1 | 概念模型与 YAML 形态 | ✅ 确认（4 概念：Role / Endpoint / Process / Binding） |
| 2 | 网关只做注册和控制，不代理数据 | ✅ 确认 |
| 3 | LLM 端点的形态 | ✅ **方案 B：vLLM/SGLang 原生进程**，RUAInfer 托管进程组、登记与健康检查；请求中断靠客户端断开连接 |
| 4 | 资源释放与 KV 清理 | ✅ 确认：session 级释放本机 `/dev/shm` 帧；全局 `reset_prefix_cache`（可选）；整栈显存与 KV 随“一键终止”彻底释放 |
| 5 | E2E 验收机器 | ✅ ssh `b300`，**严格只用 GPU 2**（不动 GPU 3 及其他卡） |
| 6 | 一键终止 | ✅ 确认：提供 `ruainfer stop` CLI 与 `POST /v1/admin/shutdown` 一键终止机器人推理进程 |
| 7 | 数据面范围（第一阶段） | ✅ 确认：第一阶段只做同机多进程 `/dev/shm` 零拷贝（vLLM 读 `file:///dev/shm/...`，感知端点直接 `mmap`，0 拷贝、0 网络跳数），端云协同归入 Roadmap |
| 8 | CLI 接口与裁剪 | ✅ 确认：单入口 `ruainfer` 仅保留 `serve / stop / status / doctor`，移除 `bench`、`quantize` 与 `ruainfer-*` 脚本别名 |
| 9 | `lento` 呈现方式 | ✅ 确认：核心代码零 `lento` 硬编码，删掉 `ruainfer/stacks/`，`lento` 仅作为 `configs/lento/*.yaml` 官方 preset |

---

## 10. 生命周期：一键终止（`ruainfer stop`）

**目标**：操作员在机器人任务结束或需要紧急停机时，执行一条命令或一次 HTTP 调用即可同时终止本机所有托管推理进程，100% 回收 GPU 显存（模型权重与 KV cache 随进程退出彻底释放），且绝不误杀共享服务器上的其他用户进程。

```mermaid
flowchart LR
  U["操作员：ruainfer stop<br/>或 POST /v1/admin/shutdown"] --> GW["本地 Gateway / State File"]
  GW -->|"校验 pid + start_ticks + pgid"| L["按进程组逆序终止：SIGTERM → 等待(15s) → SIGKILL"]
  L --> C["清理 MPS（若启用）、清理 /dev/shm 媒体文件、移除 state file"]
```

- **状态持久化**：`ruainfer serve` 启动时将所有拉起端点的 `(endpoint_name, pid, pgid, start_ticks, cmdline_markers)` 持久化写入 `~/.cache/ruainfer/stacks/<stack>.json`（或 `--state-file`）。即使 gateway 意外退出，单独运行 `ruainfer stop` 仍能完成清理。
- **严格归属校验**：停止前校验 `/proc/<pid>/stat` 中的 `start_ticks` 及命令行标记（覆盖 OpenAI server 与 `--serve-role` worker，修复旧版仅校验 `--port` 导致漏匹配的问题），绝不误杀同机租户进程。
- **整组终止**：始终以 `os.killpg(pgid, ...)` 逆序向整个进程组发信号（先 `SIGTERM`，在超时窗口内持续检查整个进程组存活状态，超时后 `SIGKILL`），确保 `TP>1` 派生的 GPU worker 子进程一并退出、显存彻底清零。
- **双入口**：
  - CLI：`ruainfer stop [--stack NAME] [--endpoint NAME]`
  - HTTP：`POST /v1/admin/shutdown`（默认绑定 localhost，支持部分停止 `?endpoint=molmo`）。
