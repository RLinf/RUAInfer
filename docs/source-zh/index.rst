RUAInfer 中文文档
===================

**RUAInfer** 面向新一代 **Robot Use Agent (RUA)** 多智能体系统（如 RPent），提供最优的具身智能推理方案。

`English Documentation <../en/index.html>`_

.. list-table::
   :widths: 54 46
   :align: center

   * - .. figure:: ../../assets/demo_real_compare.gif
          :alt: 真机同步与异步闭环对比演示
          :width: 100%

          **真机对比**：同步基线（无 Observer，33.5s）vs. 异步闭环（RUAInfer + Observer，17.6s）
     - .. figure:: ../../assets/demo_sim_compare.gif
          :alt: 仿真同步与异步闭环对比演示
          :width: 100%

          **仿真对比（LIBERO-Dynamic）**：同步基线（无 Observer，23.2s）vs. 异步闭环（RUAInfer + Observer，15.3s）

.. toctree::
   :maxdepth: 2
   :caption: 开始使用

   RUAInfer 简介 <rst_source/get_started/overview>
   安装指南 <rst_source/get_started/installation>
   快速开始 <rst_source/get_started/quickstart>

.. toctree::
   :maxdepth: 2
   :caption: 系统架构

   服务接口与角色契约 <rst_source/architecture/protocol>
   推理栈、引擎与 CUDA MPS <rst_source/architecture/stacks>

.. toctree::
   :maxdepth: 2
   :caption: 硬件与性能评测

   硬件配置与定制算子 <rst_source/hardware/index>
   性能榜单与待补测清单 <rst_source/benchmarks/index>

.. toctree::
   :maxdepth: 2
   :caption: 开发与贡献

   开发规范与测试 <rst_source/development/contributing>
