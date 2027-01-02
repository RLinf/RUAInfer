硬件预设与按需算子插件
========================

目标 GPU 拓扑与算子加速直接在 YAML 端点配置（如 ``configs/lento/`` ）与按需插件（ ``ruainfer/plugins/`` ）中显式声明。

.. list-table::
   :header-rows: 1

   * - 预设文件
     - GPU / 架构
     - 卡数
     - 精度
     - 按需插件 / 算子
     - CUDA MPS
     - 状态
   * - ``a800_8gpu.yaml``
     - NVIDIA A800-SXM4-80GB (``sm80``)
     - 8
     - ``bf16``
     - 原生 vLLM + FA2 + DFlash2 + ``molmo_point_ngram``
     - ``false``
     - **已验证**
   * - ``h100_8gpu.yaml``
     - NVIDIA H100 80GB HBM3 (``sm90a``)
     - 8
     - ``bf16`` / ``fp8``
     - ``hopper_fused`` (``sm90_hopper``) + ``molmo_point_ngram``
     - ``false``
     - **已验证**
   * - ``configs/rua_r1/h100_8gpu_sglang_dflash2.yaml``
     - NVIDIA H100 80GB HBM3 (``sm90a``)
     - 8
     - ``bf16`` / 按需 ``fp8``
     - SGLang ``0.5.22`` + FA3 + DFlash2 + NCCL NVLS
     - ``false``
     - **已验证**
   * - ``b300_1gpu.yaml``
     - NVIDIA B300 275GB (``sm103a``)
     - 1
     - ``nvfp4`` (+ ``fp8``)
     - ``blackwell_megakernel`` (``sm103_blackwell``) + ``molmo_point_ngram``
     - ``true``
     - **已验证**

预设与插件说明
----------------

- **8× A800 (``configs/lento/a800_8gpu.yaml``)** ：8 卡无损 BF16 部署（ ``Qwen3.8-27B`` TP=8 + DFlash2，``Molmo2-8B`` 位于 GPU 6，``FastSAM-x + SigLIP2`` 位于 GPU 7）。
- **8× H100 (``configs/lento/h100_8gpu.yaml``)** ：通过 ``hopper_fused`` 插件按需开启 SM90a Hopper CUDA 算子（GDN 解码 ``grid_v=4``、MNNVL AllReduce + GemmaRMSNorm 融合与 ``--local-argmax-reduction``）。
- **8× H100 RUA-R1 SGLang (``configs/rua_r1/h100_8gpu_sglang_dflash2.yaml``)** ：独立的 SGLang ``0.5.22`` + ``DFlash2`` （ ``TP=8`` ）预设，默认无损 BF16（解码 ``473.03 tok/s``，较 BF16 NoSpec ``TP=8`` 解码 ``2.69×`` / warm E2E ``2.02×`` ）；通过 ``args.shared_expert_tp1: true`` 按需切换 FP8 Block128 可达 ``590.00 tok/s`` （解码 ``3.35×`` ）。
- **1× B300 (``configs/lento/b300_1gpu.yaml``)** ：单卡 CUDA MPS 混部并通过 ``blackwell_megakernel`` 插件同时注入 ``DeployWorkerExtension`` 与 ``--override-generation-config`` ，使直连请求稳定命中 `PEAR <https://github.com/mit-han-lab/pear>`_ SM103a Persistent Megakernel + DFlash2 SpecSampler。

八卡 A800 上的 Lento Ultrafast 后端
-------------------------------------

可选的 ``ultrafast`` 后端面向 LIBERO 双相机场景，使用 BF16、TP8、CUDA Graph、
前缀缓存和 DFlash2，每次提出 7 个草稿 token。工作进程使用可扩展显存分配，在每张卡 85% 的固定显存上限内捕获计算图。原有 A800 预设保持不变。

在 Linux 主机上准备 8 张支持全互联访问的 A800 80 GB 显卡和支持 CUDA 13 的驱动。
按照 `Ultrafast-Embodied 环境说明 <https://github.com/Ultrafast-Embodied/Ultrafast-Embodied/tree/582229304b28c576f6187780c3dbcff95a3f6b34/RUA#2-quick-start>`_
准备系统依赖、模型权重和 LIBERO 资源，将 ``VLA_MODELS`` 与 ``LIBERO_ASSETS``
设为绝对路径。工作进程会执行该仓库的环境脚本，使用其中的 Python 3.12 环境、
模型实现及编译好的算子。请使用可信来源并固定到下列版本。

.. code-block:: bash

   git clone https://github.com/Ultrafast-Embodied/Ultrafast-Embodied.git
   git -C Ultrafast-Embodied checkout 582229304b28c576f6187780c3dbcff95a3f6b34
   export ULTRAFAST_LENTO_ROOT="$PWD/Ultrafast-Embodied/RUA/Lento-1.0"
   bash "$ULTRAFAST_LENTO_ROOT/scripts/run.sh" --check

在同一终端切回已安装 RUAInfer 的仓库根目录，启动服务。
仅检查部署计划时可以追加 ``--dry-run``，无需安装 GPU 依赖。

.. code-block:: bash

   ruainfer serve -c configs/lento/a800_8gpu_ultrafast.yaml --timeout 900

CUDA Graph 预热完成后，通过 ``GET http://127.0.0.1:8080/v1/ruainfer/manifest`` 查看服务。
同一工作进程在 26793 端口提供 Planner 和 Observer，在 28320 和 29324 端口分别提供
Grounder 和 Segmenter。三个端口均只监听本机回环地址。
四个角色通过原生协议一起启动，支持单条非流式请求和 Lento Python 工具，表面定位使用
512 × 512 相机图像。此预设不支持 ``--harness``、部分角色启动、回合结束时驱逐 KV、
私有地图 RPC 或 Planner Preview。
