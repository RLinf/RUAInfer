# 贡献指南

欢迎为 **RUAInfer** 贡献代码与文档！本指南说明如何搭建本地轻量级开发环境、遵守仓库架构约束、运行必需检查并提交 Pull Request。

## 1. 开发流程

### 第 1 步：Fork 并克隆仓库

在 GitHub 上 fork [RLinf/RUAInfer](https://github.com/RLinf/RUAInfer)，克隆到本地并配置 `upstream`：

```bash
git clone https://github.com/<your-username>/RUAInfer.git
cd RUAInfer
git remote add upstream https://github.com/RLinf/RUAInfer.git
```

每次改动从 `main` 新建功能分支：

```bash
git checkout -b feat/my-change
```

### 第 2 步：搭建轻量级 CPU 开发环境

RUAInfer 将核心依赖（`httpx`、`msgpack`、`numpy`、`PyYAML`、`pydantic`）保持为纯 CPU 轻量级依赖，无需安装 CUDA、`torch`、`vllm` 或 `sglang` 即可运行开发测试与文档构建：

```bash
./ruainfer-install.sh --venv .venv-dev --extras dev,docs
source .venv-dev/bin/activate
pre-commit install
```

如需在本机启动 GPU 推理或导出量化权重，请额外安装对应 extras（如 `--extras vllm,dev` 或 `--extras sglang,dev`），或使用 `scripts/env_setup/` 下的硬件环境脚本。

### 第 3 步：遵守仓库架构红线

- **与 RPent 严格解耦**：`ruainfer/` 下任何模块绝对禁止 `import rpent` 或 `import robots`。与外部具身智能体框架的所有交互必须通过 HTTP 与 **RUAInfer Protocol v1**（`GET /v1/ruainfer/manifest`、`planner` / `observer` 的 OpenAI HTTP 接口，以及 `grounder.*` / `segmenter.*` / `am_actor.*` / `custom.*` 角色 RPC）。
- **纯角色化协议**：严禁在网络协议中暴露或保留模型名称前缀（如 `molmo.*`、`fast_perception.*`、`sam3.*`）。所有 RPC 方法必须使用纯角色命名空间。
- **统一像素坐标约定**：全栈统一使用 `point_xy = [x, y]`（即 `[col, row]`）与 `box_xyxy = [x1, y1, x2, y2]`。若底层模型使用 `[row, col]`，必须在模型适配器内部完成转换，不得泄漏到协议层。
- **GPU 依赖延迟导入**：`torch`、`vllm`、`sglang` 及自定义 CUDA 算子必须在运行时按需延迟导入，确保纯 CPU 环境下 `import ruainfer`、CLI 帮助与全量单元测试正常执行。
- **版权头与目录规范**：所有 `.py` 与 `.sh` 文件必须包含 Apache-2.0 版权头（`# Copyright 2026 The RUAInfer Authors.`）；`ruainfer/` 与 `tests/unit_tests/` 下的每个包目录必须包含 `__init__.py`。
- **代码风格与测试**：遵循 `pyproject.toml` 中的 Ruff 规范（`line-length = 88`、`target-version = "py311"`、`CPY001`、Google 风格 docstring）。新增功能与修复必须附带可在纯 CPU 离线运行的单元测试（`tests/unit_tests/`）。

### 第 4 步：运行检查与同步文档

提交 PR 前请运行全套检查：

```bash
# 运行 Ruff 格式化、lint 与 layout 检查
pre-commit run --all-files

# 检查仓库布局、导入边界与协议规范
./tests/tooling/run.sh layout

# 运行全量离线 CPU 单元测试
pytest tests/unit_tests -v

# 运行环境与配置自检
ruainfer doctor
```

当改动影响用户可见行为、命令行参数、配置文件或评测数据时：

- 请遵循 [docs/STYLE_GUIDE.md](docs/STYLE_GUIDE.md)，保持 `docs/source-en/` 与 `docs/source-zh/` 中英文文档同步；
- **严禁编造或外推未实测数据**：所有评测数字必须来自 `benchmarks/results/` 下已归档的原始 JSON/报告，尚未测量的项必须明确标注 `TBD`；
- 构建双语 Sphinx 文档并开启警告即错误检查：

```bash
sphinx-build -b html -E -N -W --keep-going docs/source-en docs/build/html-en
sphinx-build -b html -E -N -W --keep-going docs/source-zh docs/build/html-zh
```

### 第 5 步：提交与创建 Pull Request

Commit message 请遵循 [Conventional Commits](https://www.conventionalcommits.org/)：

```text
<type>(<optional-scope>): <description>
```

常用 type：`feat`、`fix`、`docs`、`test`、`ci`、`refactor`、`perf`、`style`、`build`、`chore`。示例：

```text
feat(engines): add sglang launch command builder for h100
fix(protocol): unlink shm handle after rpc error
docs(benchmarks): archive verified a800 dflash2 metrics
```

推送分支并向 `RLinf/RUAInfer:main` 提交 PR，在描述中注明改动背景、关联 issue、运行的 CPU 自检及 GPU/端到端实测情况。

## 2. 项目红线

- 不得通过删除或弱化失败测试来绕过 CI。
- 不得提交凭据、运行日志、模型权重文件或未经实测的虚构性能数据。
- 必需单元测试与结构检查不得依赖外网、在线模型服务或 GPU 设备。

## 3. 负责任地使用 AI

欢迎使用 AI 编程助手，但贡献者应对自己提交的所有代码负责：

- 提交前逐行审阅完整 diff；
- 亲自运行相关测试与构建验证；
- 保持 PR 聚焦、清晰、可评审。

## 4. 获取帮助

- 在 [GitHub Issues](https://github.com/RLinf/RUAInfer/issues) 中提交问题反馈或功能建议。
