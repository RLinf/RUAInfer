硬件配置与定制算子
====================

硬件配置文件位于 ``configs/hardware/`` 与 ``ruainfer/hardware/profiles.py`` 。

.. list-table::
   :header-rows: 1

   * - 配置档案
     - GPU / 架构
     - 最大卡数
     - 默认精度
     - 定制算子
     - CUDA MPS 默认值
     - 状态
   * - ``a800``
     - NVIDIA A800-SXM4-80GB (``sm80``)
     - 8
     - ``bf16``
     - 原生 vLLM + FA2 + DFlash2/MTP3
     - ``false``
     - **已验证**
   * - ``h100``
     - NVIDIA H100 80GB HBM3 (``sm90a``)
     - 8
     - ``bf16``/``fp8``
     - ``sm90_hopper`` (``hopper_qwen38_ops.cu``)
     - ``false``
     - **已验证**
   * - ``b300``
     - NVIDIA B300 275GB (``sm103a``)
     - **1（仅限单卡）**
     - ``nvfp4`` (+ ``fp8``)
     - ``sm103_blackwell`` (NVFP4/BF16 Persistent Megakernel)
     - ``true``
     - **已验证**
   * - ``mi325x``
     - AMD Instinct MI325X 256GB (``gfx942``)
     - 8
     - ``bf16``
     - 原生 vLLM ROCm + AITER（无定制算子）
     - ``false``
     - **TBD**
   * - ``rtx4090``
     - NVIDIA RTX 4090 24GB (``sm89``)
     - 8
     - ``fp8`` （模板）
     - 暂无
     - ``false``
     - **TBD**
   * - ``domestic``
     - 国产加速卡（昇腾/DCU/沐曦等）
     - 8
     - ``bf16`` （模板）
     - 后端适配待补齐
     - ``false``
     - **TBD**

分硬件说明
------------

- **8× A800** (``a800.yaml``) ：SM80 缺少硬件 FP8/NVFP4 TensorCore，全栈采用无损 BF16（ ``Qwen3.8-27B`` TP=8 低并发用 DFlash2、中并发用 MTP3、``c>=64`` 关闭投机；``Molmo2-8B`` 位于 GPU 6；``FastSAM-x + SigLIP2`` 位于 GPU 7）。
- **8× H100** (``h100.yaml``) ：SM90a Hopper CUDA 算子加速 GDN 解码（ ``grid_v=4``）、MNNVL AllReduce + GemmaRMSNorm 融合与 ``--local-argmax-reduction``，支持 ``TP=8`` 低延迟与 ``DP=2 × TP=4`` FP8 高吞吐拓扑。
- **1× B300** (``b300.yaml``) ：严格单卡部署（ ``max_gpus: 1``，275 GiB HBM3e），结合离线 Four-Six NVFP4 + 静态 FP8 量化（ ``scripts/quantize/export_qwen38_nvfp4.py``、``export_molmo2_nvfp4.py``）、集成自上游 `PEAR <https://github.com/mit-han-lab/pear>`_ 的 SM103a Persistent Megakernel + DFlash2（RUAInfer 负责将其封装集成到多角色 vLLM 栈并结合通用 CUDA MPS 实现单卡混部），以及通用单卡 CUDA MPS 实现三服务（ ``VLLM::EngineCore`` ）同卡混部。
- **3× MI325X** (``mi325x.yaml``，栈配置 ``lento/mi325x_3gpu.yaml``) ：ROCm 没有 CUDA MPS，每个角色独占一张卡（ ``Qwen3.8-27B`` TP=1 BF16 + MTP 位于 GPU 4，``Molmo2-8B`` 位于 GPU 5，``FastSAM-x + SigLIP2`` 位于 GPU 6）。使用上游 vLLM ROCm 与 AITER（ ``VLLM_ROCM_USE_AITER=1``、``ROCM_AITER_FA``），不使用任何 NVIDIA 专用算子。在 ``vllm/vllm-openai-rocm:v0.28.0`` 镜像中测试（vLLM 0.28.0，与 NVIDIA 栈一致）；该镜像的 torchvision 不带 GPU 算子，需用 ``--no-deps`` 从 ``https://download.pytorch.org/whl/rocm7.2`` 安装 ``torchvision==0.27.1+rocm7.2`` 供 FastSAM 的 NMS 使用。整栈通过 ``scripts/preflight/preflight_all.sh``；端到端与性能数据待补（TBD）。
