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
   * - ``mi325x_3gpu.yaml``
     - AMD Instinct MI325X 256GB (``gfx942``)
     - 3
     - ``bf16``
     - 原生 vLLM ROCm + AITER + ``molmo_point_ngram``
     - ``false``
     - **TBD**

预设与插件说明
----------------

- **8× A800 (``configs/lento/a800_8gpu.yaml``)** ：8 卡无损 BF16 部署（ ``Qwen3.8-27B`` TP=8 + DFlash2，``Molmo2-8B`` 位于 GPU 6，``FastSAM-x + SigLIP2`` 位于 GPU 7）。
- **8× H100 (``configs/lento/h100_8gpu.yaml``)** ：通过 ``hopper_fused`` 插件按需开启 SM90a Hopper CUDA 算子（GDN 解码 ``grid_v=4``、MNNVL AllReduce + GemmaRMSNorm 融合与 ``--local-argmax-reduction``）。
- **8× H100 RUA-R1 SGLang (``configs/rua_r1/h100_8gpu_sglang_dflash2.yaml``)** ：独立的 SGLang ``0.5.22`` + ``DFlash2`` （ ``TP=8`` ）预设，默认无损 BF16（解码 ``473.03 tok/s``，较 BF16 NoSpec ``TP=8`` 解码 ``2.69×`` / warm E2E ``2.02×`` ）；通过 ``args.shared_expert_tp1: true`` 按需切换 FP8 Block128 可达 ``590.00 tok/s`` （解码 ``3.35×`` ）。
- **1× B300 (``configs/lento/b300_1gpu.yaml``)** ：单卡 CUDA MPS 混部并通过 ``blackwell_megakernel`` 插件同时注入 ``DeployWorkerExtension`` 与 ``--override-generation-config`` ，使直连请求稳定命中 `PEAR <https://github.com/mit-han-lab/pear>`_ SM103a Persistent Megakernel + DFlash2 SpecSampler。
- **3× MI325X (``configs/lento/mi325x_3gpu.yaml``)** ：ROCm 没有 CUDA MPS，每个角色独占一张卡（ ``Qwen3.8-27B`` TP=1 BF16 + MTP 位于 GPU 4，``Molmo2-8B`` 位于 GPU 5，``FastSAM-x + SigLIP2`` 位于 GPU 6）。使用上游 vLLM ROCm 与 AITER（ ``VLLM_ROCM_USE_AITER=1``、``ROCM_AITER_FA``），不使用任何 NVIDIA 专用算子。在 ``vllm/vllm-openai-rocm:v0.28.0`` 镜像中测试（vLLM 0.28.0，与 NVIDIA 栈一致）；该镜像的 torchvision 不带 GPU 算子，需用 ``--no-deps`` 从 ``https://download.pytorch.org/whl/rocm7.2`` 安装 ``torchvision==0.27.1+rocm7.2`` 供 FastSAM 的 NMS 使用。端到端与性能数据待补（TBD）。
