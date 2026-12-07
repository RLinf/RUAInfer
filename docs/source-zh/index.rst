.. _home:

欢迎使用 RUAInfer
=================

.. image:: ../../assets/ruainfer_logo.png
   :alt: RUAInfer
   :class: ruainfer-home-logo

**RUAInfer** 是面向多智能体 **Robot-Use-Agent (RUA)** 系统（如 `RPent <https://github.com/RLinf/RPent>`_）打造的推理基础设施。它位于上层 RUA 智能体框架与底层通用推理引擎（**vLLM**、**SGLang** 与端侧 **Strata9**）之间，将机器人控制与规划逻辑同 GPU 推理彻底解耦，提供面向角色、服务物理闭环的统一运行时。

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: 快速开始
      :link: rst_source/get_started/quickstart
      :link-type: doc

      一键启动 ``Lento`` 推理栈，并通过 RPent 或 Python SDK 接入。

   .. grid-item-card:: RUAInfer 简介
      :link: rst_source/get_started/overview
      :link-type: doc

      了解生态定位、核心理念、角色抽象与架构设计原则。

   .. grid-item-card:: 服务接口与角色契约
      :link: rst_source/architecture/protocol
      :link-type: doc

      查看六大 ``ModelRole`` 契约、OpenAI HTTP 与二进制 Role RPC。

   .. grid-item-card:: 推理栈、引擎与 MPS
      :link: rst_source/architecture/stacks
      :link-type: doc

      了解 ``RUAStack`` 编排、多引擎槽位与 CUDA MPS 单卡混部。

   .. grid-item-card:: 硬件配置与性能榜单
      :link: rst_source/benchmarks/index
      :link-type: doc

      查看 A800、H100 与单卡 B300 实测吞吐、延迟与端到端表现。

   .. grid-item-card:: 开发规范与测试
      :link: rst_source/development/contributing
      :link-type: doc

      运行单元测试、目录边界检查、Ruff 校验与双语文档构建。

环境安装请见 :doc:`安装指南 <rst_source/get_started/installation>`，各硬件平台内核与配置文件详情见 :doc:`硬件配置与定制算子 <rst_source/hardware/index>`。

.. container:: ruainfer-home-demos

   .. rubric:: 闭环对比演示

   .. grid:: 1 1 2 2
      :gutter: 3

      .. grid-item-card:: 真机同步 vs. 异步闭环
         :class-card: ruainfer-demo-card

         .. image:: ../../assets/demo_real_compare.gif
            :alt: 真机同步与异步闭环对比演示

         同步基线（无 Observer，**33.5s**）vs. 异步闭环（RUAInfer + Observer，**17.6s**）。

      .. grid-item-card:: 仿真对比（LIBERO-Dynamic）
         :class-card: ruainfer-demo-card

         .. image:: ../../assets/demo_sim_compare.gif
            :alt: 仿真同步与异步闭环对比演示

         Sim Sync（无 Observer，**23.2s**）vs. Sim RUAInfer + Observer（**15.3s**）。

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: 开始使用

   RUAInfer 简介 <rst_source/get_started/overview>
   安装指南 <rst_source/get_started/installation>
   快速开始 <rst_source/get_started/quickstart>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: 系统架构

   服务接口与角色契约 <rst_source/architecture/protocol>
   推理栈、引擎与 CUDA MPS <rst_source/architecture/stacks>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: 硬件与性能评测

   硬件配置与定制算子 <rst_source/hardware/index>
   性能榜单与待补测清单 <rst_source/benchmarks/index>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: 开发与贡献

   开发规范与测试 <rst_source/development/contributing>
