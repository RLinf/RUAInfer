安装指南
==========

RUAInfer 将纯 CPU 轻量级核心/客户端 SDK 与重型 GPU 推理运行时（ ``vllm``、``sglang``、``torch`` ）彻底分离。

CPU 客户端与开发环境
----------------------

核心依赖（ ``httpx``、``msgpack``、``numpy``、``PyYAML``、``pydantic`` ）无需任何 CUDA 或 GPU 环境即可安装：

.. code-block:: bash

   git clone https://github.com/RLinf/RUAInfer.git
   cd RUAInfer
   ./ruainfer-install.sh --venv .venv
   source .venv/bin/activate

如需开发工具（ ``pytest``、``ruff`` ）或 Sphinx 文档构建依赖：

.. code-block:: bash

   ./ruainfer-install.sh --venv .venv-dev --extras dev,docs

GPU 推理服务环境
------------------

在 GPU 服务节点上安装推理 extra 或执行 ``scripts/env_setup/`` 下的硬件专属安装脚本：

.. code-block:: bash

   # 方式 A：通过 uv 安装 vLLM extra
   ./ruainfer-install.sh --venv .venv-vllm --extras vllm

   # 方式 B：硬件调优环境脚本
   bash scripts/env_setup/setup_a800.sh   # 8× A800 (SM80)
   bash scripts/env_setup/setup_h100.sh   # 8× H100 (SM90)
   bash scripts/env_setup/setup_b300.sh   # 1× B300 (SM103a)

安装完成后运行自检：

.. code-block:: bash

   ruainfer doctor
