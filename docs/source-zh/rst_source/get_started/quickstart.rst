快速开始
==========

1. 环境与硬件检测
-------------------

.. code-block:: bash

   ruainfer doctor

2. 导出离线量化权重（可选，B300 NVFP4）
-----------------------------------------

在 B300 单卡部署前，可使用 ``scripts/quantize/`` 脚本导出 Four-Six NVFP4 + 静态 FP8 权重：

.. code-block:: bash

   python scripts/quantize/export_qwen38_nvfp4.py \
     --src /path/to/Qwen3.8-27B \
     --dst /path/to/Qwen3.8-27B-NVFP4

3. 启动 ``Lento`` 推理栈
--------------------------

一键拉起 ``Lento`` 栈的四个内置角色（ ``planner``、``observer``、``grounder``、``segmenter``），默认在 ``http://127.0.0.1:8080`` 提供服务发现清单：

.. code-block:: bash

   # 1× B300（默认开启通用 CUDA MPS）
   ruainfer serve --config configs/lento/b300_1gpu.yaml

   # 8× H100
   ruainfer serve --config configs/lento/h100_8gpu.yaml

   # 8× A800
   ruainfer serve --config configs/lento/a800_8gpu.yaml

4. 从 RPent 或独立 Python SDK 接入
------------------------------------

从 RPent 接入
~~~~~~~~~~~~~~~

.. code-block:: bash

   # 模式 1：通过 GET /v1/ruainfer/manifest 自动发现所有角色
   rpent --robot libero --planner stateless --ruainfer-url http://127.0.0.1:8080

   # 模式 2：直连任意外部 OpenAI / Role-RPC 服务（无需 RUAInfer 网关）
   rpent --robot libero --planner stateless \
     --planner-url http://127.0.0.1:26793/v1 \
     --observer-url http://127.0.0.1:26793/v1 \
     --grounder-url http://127.0.0.1:28320 \
     --segmenter-url http://127.0.0.1:29324

   # 模式 3：Manifest 自动发现 + 单角色覆盖
   rpent --robot libero --planner stateless \
     --ruainfer-url http://127.0.0.1:8080 \
     --observer-url http://127.0.0.1:18001/v1

旧版 ``POST /call`` 兼容模式（ ``--harness rpent`` ，对接 ``RLinf/RPent#479`` ）：

.. code-block:: bash

   # 1. 启动 RUAInfer（仅按角色暴露端口，可用 `ruainfer status` 查看端口）
   ruainfer serve --harness rpent --config configs/lento/b300_1gpu.yaml

   # 2. 在 RPent 侧启动命令中，把上述角色端口传给 RPent 自己的参数（非 RUAInfer 参数）
   rpent --robot libero --planner flash \
     --molmo-endpoint http://127.0.0.1:<grounder_port> \
     --sam3-endpoint http://127.0.0.1:<segmenter_port>

独立 Python 客户端 SDK（ ``ruainfer.connect()`` ）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   import ruainfer

   with ruainfer.connect("http://127.0.0.1:8080") as rua:
       planner_base_url = rua.endpoints.planner.base_url
       ref = rua.shm.put_rgb(np.zeros((512, 512, 3), dtype=np.uint8))

       ground_res = rua.endpoints.grounder.ground(ref, query="the black bowl on the table")
       if ground_res.found and ground_res.point_xy is not None:
           seg_res = rua.endpoints.segmenter.segment(ref, point_xy=ground_res.point_xy)
           print(planner_base_url, ground_res.point_xy, seg_res.boxes_xyxy)

快速搭建 Tool-Calling 风格 RUA 智能体
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

如果你正在自研第三方 RUA 系统，``examples/minimal_harness.py`` 演示了基于 ``ruainfer.connect()`` 与 ``/dev/shm`` 零拷贝帧的 Function-Calling 机器人闭环（``planner`` 选择工具 -> ``locate_object`` 经由 ``grounder`` + ``segmenter`` 定位分割 -> ``grasp`` / ``place`` 控制机械臂）：

.. code-block:: bash

   # 在 CPU 上运行完整 4 步抓放 Tool-Calling 闭环示例
   python examples/minimal_harness.py --sim-only

   # 对接运行中的 GPU 服务网关（http://127.0.0.1:8080）
   python examples/minimal_harness.py --gateway-url http://127.0.0.1:8080
