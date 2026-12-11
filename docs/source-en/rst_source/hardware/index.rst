Hardware Presets & Opt-In Kernel Plugins
==========================================

Hardware targets are configured explicitly in YAML endpoint definitions (for example ``configs/lento/``) and opt-in plugins under ``ruainfer/plugins/``.

.. list-table::
   :header-rows: 1

   * - Preset
     - GPU / Arch
     - GPUs
     - Precision
     - Opt-In Plugins / Kernels
     - CUDA MPS
     - Status
   * - ``a800_8gpu.yaml``
     - NVIDIA A800-SXM4-80GB (``sm80``)
     - 8
     - ``bf16``
     - Stock vLLM + FA2 + DFlash2 + ``molmo_point_ngram``
     - ``false``
     - **Verified**
   * - ``h100_8gpu.yaml``
     - NVIDIA H100 80GB HBM3 (``sm90a``)
     - 8
     - ``bf16`` / ``fp8``
     - ``hopper_fused`` (``sm90_hopper``) + ``molmo_point_ngram``
     - ``false``
     - **Verified**
   * - ``b300_1gpu.yaml``
     - NVIDIA B300 275GB (``sm103a``)
     - 1
     - ``nvfp4`` (+ ``fp8``)
     - ``blackwell_megakernel`` (``sm103_blackwell``) + ``molmo_point_ngram``
     - ``true``
     - **Verified**

Preset & Plugin Notes
-----------------------

- **8x A800 (``configs/lento/a800_8gpu.yaml``)**: Lossless BF16 across 8 GPUs (``Qwen3.8-27B`` TP=8 with DFlash2, ``Molmo2-8B`` on GPU 6, ``FastSAM-x + SigLIP2`` on GPU 7).
- **8x H100 (``configs/lento/h100_8gpu.yaml``)**: Opt-in ``hopper_fused`` plugin enables SM90a Hopper CUDA kernels (GDN decode ``grid_v=4``, MNNVL AllReduce + GemmaRMSNorm fusion, and ``--local-argmax-reduction``).
- **1x B300 (``configs/lento/b300_1gpu.yaml``)**: Single-GPU CUDA MPS co-location with opt-in ``blackwell_megakernel`` plugin injecting both ``DeployWorkerExtension`` and ``--override-generation-config`` for `PEAR <https://github.com/mit-han-lab/pear>`_ SM103a Persistent Megakernel + DFlash2 SpecSampler execution.
