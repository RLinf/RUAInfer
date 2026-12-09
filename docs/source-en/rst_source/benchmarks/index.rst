Verified Benchmarks & Pending Checklist
=========================================

All figures below come directly from archived JSON measurements under ``benchmarks/results/``. Unmeasured platforms, engines, and sweeps are marked **TBD**.

.. image:: ../../../../assets/leaderboard-en.svg
   :alt: RUAInfer Leaderboard
   :align: center

1. Inference Speedups
-----------------------

8x A800-SXM4-80GB (SM80, Pure BF16, ``vllm==0.28.0``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Component
     - Baseline
     - Optimized
     - Measured Result
     - Source
   * - ``Qwen3.8-27B`` (TP=8, tool-call)
     - Phase-2 ``MTP5`` (0.4227 s, 428.19 tok/s)
     - ``a800_t2_coloc_sota`` (DFlash2 K=7)
     - **0.3443 s** p50, **574.48 tok/s** decode (1.34x), 7.50 accept len
     - ``a800/vllm_final_a800_t2_coloc_sota_dflash2.json``
   * - ``Qwen3.8-27B`` (TP=8, concurrency)
     - ``spec=none`` @ c=1 (96.13 / 107.14 tok/s)
     - ``DFlash2`` (c=1) / ``MTP3`` (c=32) / ``none`` (c=64)
     - c=1: 184.48 / 240.34; c=32: 1,300.74 / 2,410.35; c=64: 1,292.25 / 3,184.21 tok/s
     - ``a800/vllm_final_a800_{dflash2_low_conc_32,t4_med_conc_32,t4_high_conc_32,t4_high_conc_64}.json``
   * - ``Molmo2-8B`` (GPU 6, BF16)
     - ``M0`` (303.88 Cold-1 / 217.67 ms Warm-B2)
     - ``M2_point_ngram_shm_msgpack``
     - **224.89 ms** Cold-1 (1.35x), **145.58 ms** Warm-B2 (1.49x vs Warm-B2, 2.24x vs Cold-B2), 0.00 px drift
     - ``a800/a800_molmo_ablation.json``
   * - ``FastSAM-x + SigLIP2`` (GPU 7)
     - ``F0_eager_json`` (52.42 ms p50)
     - ``F2_cg_fp16_shm_msgpack``
     - **21.91 ms** p50 (**2.39x**), 3,613 MiB, IoU 1.000
     - ``a800/a800_fastsam_ablation.json``
   * - 3-Service Colocated Preflight
     - —
     - Qwen TP=8 + Molmo GPU 6 + FastSAM GPU 7
     - 8/8 perception + 5/5 Qwen passed (full E2E latency: **TBD**)
     - ``a800/a800_3vllm_colocated_preflight.json``

8x H100 80GB HBM3 (SM90, NVLink, ``vllm==0.28.0``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Component
     - Baseline
     - Optimized
     - Measured Result
     - Source
   * - ``Qwen3.8-27B`` (TP=8, Pure BF16)
     - ``h100_t0_tp8_safe`` (0.3223 s, 366.9 tok/s MM)
     - ``h100_t2_tp8_sota`` (MTP5 + SM90 Kernels)
     - **0.2941 s** tool p50, **430.1 tok/s** MM decode, c=32 4,788.4 tok/s
     - ``h100/vllm_028_summary.json``
   * - ``Qwen3.8-27B`` (TP=8, FP8)
     - ``h100_t0_tp8_safe``
     - ``h100_t3_tp8_fp8`` (FP8 + BF16 SSM, MTP5)
     - **522.1 tok/s** MM decode (1.42x), 437.1 tok/s E2E
     - ``h100/vllm_028_summary.json``
   * - ``Qwen3.8-27B`` (``DP=2 x TP=4``, FP8)
     - —
     - ``h100_t4_dp2_tp4_fp8`` (MTP1)
     - c=128: **14,323.2 tok/s** output (17,893.9 tok/s total)
     - ``h100/vllm_028_summary.json``
   * - ``Qwen3.8-27B`` ``DFlash2`` *(caveat)*
     - —
     - ``h100_t2_tp8_dflash2`` *(dummy draft weights)*
     - **8.25 ms/step** (121.2 steps/s); real checkpoint tok/s is **TBD**
     - ``h100/vllm_028_summary.json``
   * - ``Molmo2-8B`` (GPU 6)
     - ``M0`` (165.14 1C-Cold / 130.77 ms B2-Cached)
     - ``M3b`` (BF16 + ``point_ngram``) / ``M4`` (FP8)
     - ``M3b``: 133.83 / **91.64 ms** (1.43x); ``M4`` FP8: **78.30 ms** B2-Cached (1.67x)
     - ``h100/perception_vllm_ablations.json``
   * - ``FastSAM-x + SigLIP2`` (GPU 7)
     - ``F0`` (23.07 ms 1-cam / 36.61 ms 2-cam)
     - ``F1_fastsam_sota_fp16_cg``
     - **9.26 ms** (**2.49x**) / **14.52 ms** (**2.52x**), 4,230 MiB
     - ``h100/perception_vllm_ablations.json``
   * - 3-Service Colocated
     - —
     - Qwen TP=8 + Molmo GPU 6 + FastSAM GPU 7
     - Qwen **0.2938 s** (430.63 tok/s), Molmo **91.31 ms**, FastSAM **14.01 ms**
     - ``h100/perception_vllm_ablations.json``

1x B300 (SM103a, 275 GiB HBM3e — 1-GPU ONLY)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Component
     - Baseline
     - Optimized
     - Measured Result
     - Source
   * - ``Qwen3.8-27B-r32`` (1x B300)
     - vLLM NVFP4+DFlash2 w/o Megakernel (219.07 ms, 579.72 tok/s)
     - Integrated PEAR SM103a Megakernel + Four-Six NVFP4 + DFlash2
     - TTFT **51.65 ms** (mm) / 38.37 ms (text), L1 p50 **117.33 ms** (**1,082.41 tok/s**, **1.87x**), Long-Decode 1,196.90–1,282.71 tok/s
     - ``b300/r32_nvfp4_in_tree_megakernel.json``
   * - ``Molmo2-8B-NVFP4`` (1x B300)
     - ``B0`` (149.90 Cold-1 / 169.69 ms B2-Cold)
     - ``P0`` (NVFP4 + ``point_ngram``) / ``B2`` (``msgpack``)
     - **60.47 ms** Single-Warm (47.39 ms prewarm, 73.59 ms B2-Warm) / **123.08 ms** Cold-1
     - ``b300/p0_molmo_ablation.json``, ``b300/round3_molmo_ablation.json``
   * - ``FastSAM-x + SigLIP2`` (vLLM pooling)
     - ``F0_Legacy_InProcess`` (95.55 ms mean)
     - ``F1_vLLM_Parity`` / ``F3_vLLM_RPC_E2E``
     - ``F1``: **17.60 ms** (**5.43x**); ``F3`` RPC E2E: **29.63 ms** (**3.22x**)
     - ``b300/fastsam_vllm_ablation.json``
   * - ``SAM3`` (vLLM CG + Pair16 + msgpack)
     - ``A0`` (146.86 ms 2x7 / 25.22 ms pt)
     - ``A2_SAM1_SAM2_Msgpack_B2_BF16``
     - **106.21 ms** 2x7 / **11.81 ms** pt (9,962 MiB, IoU 0.99959)
     - ``b300/round3_sam3_ablation.json``
   * - 3-Service Single-GPU CUDA MPS
     - ``Legacy_Baseline`` (701.27 ms p50, 184.7 GiB) / ``P0`` (499.52 ms p50, 181.4 GiB)
     - ``FastSAM_vLLM_3vLLM_MPS_Lazy``
     - Combined p50 **451.10 ms** (Qwen 343.69, Molmo 74.06, FastSAM 33.36 ms), **175.2 GiB** (-6.25 GiB vs P0, -9.55 GiB vs Legacy)
     - ``b300/fastsam_vllm_libero_e2e.json``

2. E2E LIBERO / LIBERO-Dynamic Evaluation
-------------------------------------------

.. list-table::
   :header-rows: 1

   * - Hardware
     - Suite
     - Configuration
     - ``SR@600``
     - ``SR@1000``
     - ``SR@2000``
     - Status
   * - **1x B300**
     - ``LIBERO-Dynamic`` (40 tasks x L1 x traj00 x {0.03,0.06,0.09}, 120 eps)
     - ``RPent Async @ 69a070b`` Serial Baseline (``max_steps=2000``)
     - **7.50%** (9/120)
     - **15.83%** (19/120)
     - **30.83%** (37/120)
     - **Verified**
   * - **1x B300**
     - ``LIBERO-Dynamic`` (``0.03 m/s``, L1, 3 seeds x 40 = 120 eps)
     - ``Lento-Async`` (``RPent-Lento x RUAInfer NVFP4+DFlash2``, ``T=0.8``)
     - —
     - —
     - **49.17%** (59/120, ±5.77pp)
     - **Verified** (obs 0.123 s)
   * - **1x B300**
     - ``LIBERO-Dynamic`` (``0.03 m/s``, L1, 3 seeds x 40 = 120 eps)
     - ``PEAR-Native`` (``Qwen3.8-27B-PEAR-NVFP4`` + ``DFlash2``)
     - —
     - —
     - **36.67%** (44/120, ±9.46pp)
     - **Verified**
   * - **1x B300**
     - Standard ``LIBERO`` / ``LIBERO-PRO`` (40 tasks)
     - RUAInfer + RPent
     - —
     - —
     - **TBD**
     - **TBD**
   * - **8x A800 / 8x H100 / 4090 / Domestic**
     - ``LIBERO`` / ``LIBERO-Dynamic``
     - RUAInfer + RPent
     - **TBD**
     - **TBD**
     - **TBD**
     - **TBD**


Per-Suite ``LIBERO-Dynamic`` (``0.03 m/s``, L1, 3 Seeds x 40 = 120 eps, NVFP4): ``Lento`` vs. ``PEAR-Native``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Suite
     - ``Lento`` ``SR@2000`` (Mean Wall, Sim Lat)
     - ``PEAR-Native`` ``SR@2000`` (Mean Wall, Sim Lat)
     - Delta (``Lento - PEAR``)
   * - ``LIBERO-Spatial`` (30 eps)
     - **30.00%** (9/30, ``282.0 s``, ``50.3 s``)
     - **40.00%** (12/30, ``547.8 s``, ``199.8 s``)
     - **-10.00 pp**
   * - ``LIBERO-Object`` (30 eps)
     - **70.00%** (21/30, ``142.2 s``, ``30.5 s``)
     - **46.67%** (14/30, ``402.0 s``, ``186.3 s``)
     - **+23.33 pp**
   * - ``LIBERO-Goal`` (30 eps)
     - **63.33%** (19/30, ``137.0 s``, ``34.1 s``)
     - **43.33%** (13/30, ``371.4 s``, ``178.8 s``)
     - **+20.00 pp**
   * - ``LIBERO-10`` (30 eps)
     - **33.33%** (10/30, ``218.5 s``, ``54.9 s``)
     - **16.67%** (5/30, ``554.0 s``, ``256.1 s``)
     - **+16.67 pp**
   * - **Overall (4 Suites)** (120 eps)
     - **49.17%** (59/120, ``+-5.77pp``, ``194.9 s``, ``42.5 s``)
     - **36.67%** (44/120, ``+-9.46pp``, ``468.8 s``, ``205.2 s``)
     - **+12.50 pp**

3. Pending Measurements Checklist
-----------------------------------

- **B300 (1-GPU)** ``LIBERO-Dynamic`` debounced high-speed ``0.06/0.09 m/s`` & L2/L3 matrix (``0.03 m/s`` 3-seed NVFP4 Lento 49.17% vs Native PEAR 36.67% verified)
- **B300 (1-GPU)** 40-task standard ``LIBERO`` / ``LIBERO-PRO`` full evaluation
- **H100 (8-GPU)** real ``DFlash2`` draft checkpoint throughput benchmark (replacing dummy draft weights)
- **A800 (8-GPU)** & **H100 (8-GPU)** E2E ``LIBERO`` / ``LIBERO-Dynamic`` sweeps and A800 3-service colocated E2E latency benchmark
- **RTX 4090** inference microbenchmarks and E2E sweeps
- **Domestic GPUs** backend adapters, inference microbenchmarks, and E2E sweeps
- **SGLang** & **Strata9** comparative inference benchmarks against vLLM (both registered as pluggable backends)
