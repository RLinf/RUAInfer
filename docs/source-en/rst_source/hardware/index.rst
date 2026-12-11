Hardware Profiles & Kernels
=============================

Hardware specifications live under ``configs/hardware/`` and ``ruainfer/hardware/profiles.py``.

.. list-table::
   :header-rows: 1

   * - Profile
     - GPU / Arch
     - Max GPUs
     - Default Precision
     - Custom Kernels
     - CUDA MPS Default
     - Status
   * - ``a800``
     - NVIDIA A800-SXM4-80GB (``sm80``)
     - 8
     - ``bf16``
     - Stock vLLM + FA2 + DFlash2/MTP3
     - ``false``
     - **Verified**
   * - ``h100``
     - NVIDIA H100 80GB HBM3 (``sm90a``)
     - 8
     - ``bf16`` / ``fp8``
     - ``sm90_hopper`` (``hopper_qwen38_ops.cu``)
     - ``false``
     - **Verified**
   * - ``b300``
     - NVIDIA B300 275GB (``sm103a``)
     - **1 (1-GPU only)**
     - ``nvfp4`` (+ ``fp8``)
     - ``sm103_blackwell`` (NVFP4/BF16 Persistent Megakernel)
     - ``true``
     - **Verified**
   * - ``mi325x``
     - AMD Instinct MI325X 256GB (``gfx942``)
     - 8
     - ``bf16``
     - Stock vLLM ROCm + AITER (no custom kernels)
     - ``false``
     - **TBD**
   * - ``rtx4090``
     - NVIDIA RTX 4090 24GB (``sm89``)
     - 8
     - ``fp8`` (template)
     - None yet
     - ``false``
     - **TBD**
   * - ``domestic``
     - Ascend / DCU / MetaX / etc.
     - 8
     - ``bf16`` (template)
     - Backend adapters pending
     - ``false``
     - **TBD**

Hardware-Specific Notes
-------------------------

- **8x A800** (``a800.yaml``): SM80 lacks hardware FP8/NVFP4 TensorCores; all models run in lossless BF16 (``Qwen3.8-27B`` TP=8 with DFlash2 for low concurrency, MTP3 for medium concurrency, ``spec=none`` for ``c >= 64``; ``Molmo2-8B`` on GPU 6; ``FastSAM-x + SigLIP2`` on GPU 7).
- **8x H100** (``h100.yaml``): SM90a Hopper extension kernels accelerate GDN decode (``grid_v=4``), MNNVL AllReduce + GemmaRMSNorm fusion, and ``--local-argmax-reduction``, supporting both ``TP=8`` low-latency and ``DP=2 x TP=4`` FP8 high-throughput topologies.
- **1x B300** (``b300.yaml``): Strictly 1-GPU (``max_gpus: 1``, 275 GiB HBM3e). Combines offline Four-Six NVFP4 + static FP8 quantization (``scripts/quantize/export_qwen38_nvfp4.py``, ``export_molmo2_nvfp4.py``), integrated upstream `PEAR <https://github.com/mit-han-lab/pear>`_ SM103a Persistent Megakernel + DFlash2 (with RUAInfer providing hardware validation, quantization CLI, multi-role vLLM serving integration, and CUDA MPS co-location), and generic single-GPU CUDA MPS co-location for all 3 model processes (``VLLM::EngineCore``).
- **3x MI325X** (``mi325x.yaml``, stack ``lento/mi325x_3gpu.yaml``): ROCm has no CUDA MPS, so each role gets its own GPU (``Qwen3.8-27B`` TP=1 BF16 with MTP on GPU 4, ``Molmo2-8B`` on GPU 5, ``FastSAM-x + SigLIP2`` on GPU 6). Uses upstream vLLM ROCm with AITER (``VLLM_ROCM_USE_AITER=1``, ``ROCM_AITER_FA``) and none of the NVIDIA-only kernels. Tested in the ``vllm/vllm-openai-rocm:v0.28.0`` image (vLLM 0.28.0, as on the NVIDIA stacks); its torchvision has no GPU kernels, so install ``torchvision==0.27.1+rocm7.2`` from ``https://download.pytorch.org/whl/rocm7.2`` with ``--no-deps`` for FastSAM's NMS. The stack passes ``scripts/preflight/preflight_all.sh``; end-to-end and benchmark results are TBD.
