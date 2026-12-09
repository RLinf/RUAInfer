性能榜单与待补测清单
======================

以下所有数值均直接取自 ``benchmarks/results/`` 中已归档的原始评测 JSON，未测平台、引擎与端到端任务严格标为 **TBD** 。

.. image:: ../../../../assets/leaderboard-zh.svg
   :alt: RUAInfer 性能榜单
   :align: center

1. 分硬件推理加速实测汇总
---------------------------

8× NVIDIA A800-SXM4-80GB (SM80, 纯 BF16, ``vllm==0.28.0``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 模块
     - 基线配置
     - 优化配置
     - 实测结果
     - 归档来源
   * - ``Qwen3.8-27B`` (TP=8, Tool-call)
     - Phase-2 ``MTP5`` (0.4227 s, 428.19 tok/s)
     - ``a800_t2_coloc_sota`` (DFlash2 K=7)
     - **0.3443 s** p50，**574.48 tok/s** 解码（1.34×），接收长度 7.50
     - ``a800/vllm_final_a800_t2_coloc_sota_dflash2.json``
   * - ``Qwen3.8-27B`` (TP=8, 分并发)
     - ``spec=none`` @ c=1 (96.13 / 107.14 tok/s)
     - ``DFlash2`` (c=1) / ``MTP3`` (c=32) / ``none`` (c=64)
     - c=1: 184.48 / 240.34；c=32: 1,300.74 / 2,410.35；c=64: 1,292.25 / 3,184.21 tok/s
     - ``a800/vllm_final_a800_{dflash2_low_conc_32,t4_med_conc_32,t4_high_conc_32,t4_high_conc_64}.json``
   * - ``Molmo2-8B`` (GPU 6, BF16)
     - ``M0`` (303.88 Cold-1 / 217.67 ms Warm-B2)
     - ``M2_point_ngram_shm_msgpack``
     - **224.89 ms** Cold-1 (1.35×)，**145.58 ms** Warm-B2（较 Warm-B2 1.49×，较 Cold-B2 2.24×），漂移 0.00 px
     - ``a800/a800_molmo_ablation.json``
   * - ``FastSAM-x + SigLIP2`` (GPU 7)
     - ``F0_eager_json`` (52.42 ms p50)
     - ``F2_cg_fp16_shm_msgpack``
     - **21.91 ms** p50 (**2.39×**)，3,613 MiB，IoU 1.000
     - ``a800/a800_fastsam_ablation.json``
   * - 三服务混部 Preflight
     - —
     - Qwen TP=8 + Molmo GPU 6 + FastSAM GPU 7
     - 8/8 感知 + 5/5 Qwen 通过（完整端到端压测： **TBD** ）
     - ``a800/a800_3vllm_colocated_preflight.json``

8× NVIDIA H100 80GB HBM3 (SM90, NVLink, ``vllm==0.28.0``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 模块
     - 基线配置
     - 优化配置
     - 实测结果
     - 归档来源
   * - ``Qwen3.8-27B`` (TP=8, 纯 BF16)
     - ``h100_t0_tp8_safe`` (0.3223 s, 366.9 tok/s)
     - ``h100_t2_tp8_sota`` (MTP5 + SM90 算子)
     - **0.2941 s** p50，**430.1 tok/s** 多模态解码，c=32 4,788.4 tok/s
     - ``h100/vllm_028_summary.json``
   * - ``Qwen3.8-27B`` (TP=8, FP8)
     - ``h100_t0_tp8_safe``
     - ``h100_t3_tp8_fp8`` (FP8 + BF16 SSM, MTP5)
     - **522.1 tok/s** 多模态解码 (1.42×)，E2E 437.1 tok/s
     - ``h100/vllm_028_summary.json``
   * - ``Qwen3.8-27B`` (``DP=2 × TP=4``, FP8)
     - —
     - ``h100_t4_dp2_tp4_fp8`` (MTP1)
     - c=128: **14,323.2 tok/s** 输出（总吞吐 17,893.9 tok/s）
     - ``h100/vllm_028_summary.json``
   * - ``Qwen3.8-27B`` ``DFlash2`` *(说明)*
     - —
     - ``h100_t2_tp8_dflash2`` *(仅合成草稿权重)*
     - **8.25 ms/step** (121.2 steps/s)；真实权重吞吐为 **TBD**
     - ``h100/vllm_028_summary.json``
   * - ``Molmo2-8B`` (GPU 6)
     - ``M0`` (165.14 1C-Cold / 130.77 ms B2-Cached)
     - ``M3b`` (BF16 + ``point_ngram``) / ``M4`` (FP8)
     - ``M3b``: 133.83 / **91.64 ms** (1.43×)；``M4`` FP8: **78.30 ms** (1.67×)
     - ``h100/perception_vllm_ablations.json``
   * - ``FastSAM-x + SigLIP2`` (GPU 7)
     - ``F0`` (23.07 ms 单目 / 36.61 ms 双目)
     - ``F1_fastsam_sota_fp16_cg``
     - **9.26 ms** (**2.49×**) / **14.52 ms** (**2.52×**)，4,230 MiB
     - ``h100/perception_vllm_ablations.json``
   * - 三服务同机混部
     - —
     - Qwen TP=8 + Molmo GPU 6 + FastSAM GPU 7
     - Qwen **0.2938 s** (430.63 tok/s)，Molmo **91.31 ms**，FastSAM **14.01 ms**
     - ``h100/perception_vllm_ablations.json``

1× NVIDIA B300 (SM103a, 275 GiB HBM3e — 仅限单卡)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 模块
     - 基线配置
     - 优化配置
     - 实测结果
     - 归档来源
   * - ``Qwen3.8-27B-r32`` (1× B300)
     - vLLM NVFP4+DFlash2 无 Megakernel (219.07 ms, 579.72 tok/s)
     - 集成 PEAR SM103a Megakernel + Four-Six NVFP4 + DFlash2
     - TTFT **51.65 ms**（双图）/ 38.37 ms（纯文本），L1 p50 **117.33 ms** (**1,082.41 tok/s**，**1.87×**)，Long-Decode 1,196.90–1,282.71 tok/s
     - ``b300/r32_nvfp4_in_tree_megakernel.json``
   * - ``Molmo2-8B-NVFP4`` (1× B300)
     - ``B0`` (149.90 Cold-1 / 169.69 ms B2-Cold)
     - ``P0`` (NVFP4 + ``point_ngram``) / ``B2`` (``msgpack``)
     - **60.47 ms** Single-Warm (47.39 ms prewarm, 73.59 ms B2-Warm) / **123.08 ms** Cold-1
     - ``b300/p0_molmo_ablation.json``, ``b300/round3_molmo_ablation.json``
   * - ``FastSAM-x + SigLIP2`` (vLLM 池化)
     - ``F0_Legacy_InProcess`` (95.55 ms mean)
     - ``F1_vLLM_Parity`` / ``F3_vLLM_RPC_E2E``
     - ``F1``: **17.60 ms** (**5.43×**)；``F3`` RPC E2E: **29.63 ms** (**3.22×**)
     - ``b300/fastsam_vllm_ablation.json``
   * - ``SAM3`` (vLLM CG + Pair16 + msgpack)
     - ``A0`` (146.86 ms 2×7 / 25.22 ms 单点)
     - ``A2_SAM1_SAM2_Msgpack_B2_BF16``
     - **106.21 ms** 2×7 / **11.81 ms** 单点 (9,962 MiB, IoU 0.99959)
     - ``b300/round3_sam3_ablation.json``
   * - 单卡三服务 CUDA MPS
     - ``Legacy_Baseline`` (701.27 ms p50, 184.7 GiB) / ``P0`` (499.52 ms p50, 181.4 GiB)
     - ``FastSAM_vLLM_3vLLM_MPS_Lazy``
     - 组合 p50 **451.10 ms** (Qwen 343.69, Molmo 74.06, FastSAM 33.36 ms)，**175.2 GiB** (较 P0 省 6.25 GiB，较 Legacy 省 9.55 GiB)
     - ``b300/fastsam_vllm_libero_e2e.json``

2. 端到端 LIBERO / LIBERO-Dynamic 评测结果
--------------------------------------------

.. list-table::
   :header-rows: 1

   * - 硬件
     - 评测集
     - 配置
     - ``SR@600``
     - ``SR@1000``
     - ``SR@2000``
     - 状态
   * - **1× B300**
     - ``LIBERO-Dynamic`` (40 tasks × L1 × traj00 × {0.03,0.06,0.09}, 120 局)
     - ``RPent Async @ 69a070b`` 串行基线 (``max_steps=2000``)
     - **7.50%** (9/120)
     - **15.83%** (19/120)
     - **30.83%** (37/120)
     - **已验证**
   * - **1× B300**
     - ``LIBERO-Dynamic`` (``0.03 m/s``, L1, 3 seeds × 40 = 120 局)
     - ``Lento-Async`` (``RPent-Lento × RUAInfer NVFP4+DFlash2``, ``T=0.8``)
     - —
     - —
     - **49.17%** (59/120, ±5.77pp)
     - **已验证** (obs 0.123 s)
   * - **1× B300**
     - ``LIBERO-Dynamic`` (``0.03 m/s``, L1, 3 seeds × 40 = 120 局)
     - ``PEAR-Native`` (``Qwen3.8-27B-PEAR-NVFP4`` + ``DFlash2``)
     - —
     - —
     - **36.67%** (44/120, ±9.46pp)
     - **已验证**
   * - **1× B300**
     - 标准 ``LIBERO``/``LIBERO-PRO`` (40 tasks)
     - RUAInfer + RPent
     - —
     - —
     - **TBD**
     - **TBD**
   * - **8× A800 / 8× H100 / 4090 / 国产卡**
     - ``LIBERO``/``LIBERO-Dynamic``
     - RUAInfer + RPent
     - **TBD**
     - **TBD**
     - **TBD**
     - **TBD**


``LIBERO-Dynamic`` (``0.03 m/s``, L1, 3 Seeds × 40 = 120 局, NVFP4) 分任务套件对比：``Lento`` vs. ``PEAR-Native``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 任务套件 (Suite)
     - ``Lento`` ``SR@2000`` (平均 Wall, Sim Lat)
     - ``PEAR-Native`` ``SR@2000`` (平均 Wall, Sim Lat)
     - 差值 (``Lento - PEAR``)
   * - ``LIBERO-Spatial`` (30 局)
     - **30.00%** (9/30, ``282.0 s``, ``50.3 s``)
     - **40.00%** (12/30, ``547.8 s``, ``199.8 s``)
     - **-10.00 pp**
   * - ``LIBERO-Object`` (30 局)
     - **70.00%** (21/30, ``142.2 s``, ``30.5 s``)
     - **46.67%** (14/30, ``402.0 s``, ``186.3 s``)
     - **+23.33 pp**
   * - ``LIBERO-Goal`` (30 局)
     - **63.33%** (19/30, ``137.0 s``, ``34.1 s``)
     - **43.33%** (13/30, ``371.4 s``, ``178.8 s``)
     - **+20.00 pp**
   * - ``LIBERO-10`` (30 局)
     - **33.33%** (10/30, ``218.5 s``, ``54.9 s``)
     - **16.67%** (5/30, ``554.0 s``, ``256.1 s``)
     - **+16.67 pp**
   * - **Overall (4 Suites)** (120 局)
     - **49.17%** (59/120, ``±5.77pp``, ``194.9 s``, ``42.5 s``)
     - **36.67%** (44/120, ``±9.46pp``, ``468.8 s``, ``205.2 s``)
     - **+12.50 pp**

3. 待补测清单
---------------

- **B300（单卡）** ``LIBERO-Dynamic`` 高速 ``0.06/0.09 m/s`` 防抖与 L2/L3 矩阵（``0.03 m/s`` 3-seed NVFP4 Lento 49.17% vs 原生 PEAR 36.67% 已验证）
- **B300（单卡）** 40 任务标准 ``LIBERO``/``LIBERO-PRO`` 完整跑测
- **H100（8 卡）** 真实 ``DFlash2`` 草稿权重评测（替换当前合成草稿权重）
- **A800（8 卡） ** 与**H100（8 卡）** 端到端 ``LIBERO``/``LIBERO-Dynamic`` 评测（含 A800 混部端到端延迟压测）
- **RTX 4090** 推理微基准与端到端评测
- **国产加速卡** 后端适配与推理/端到端基准评测
- **SGLang** 与 **Strata9** 引擎后端对比评测
