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
   * - ``configs/rua_r1/h100_8gpu_sglang_dflash2.yaml``
     - NVIDIA H100 80GB HBM3 (``sm90a``)
     - 8
     - ``bf16`` / opt-in ``fp8``
     - SGLang ``0.5.22`` + FA3 + DFlash2 + NCCL NVLS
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
- **8x H100 RUA-R1 SGLang (``configs/rua_r1/h100_8gpu_sglang_dflash2.yaml``)**: Standalone SGLang ``0.5.22`` + ``DFlash2`` (``TP=8``) preset defaulting to lossless BF16 (``473.03 tok/s`` decode, ``2.69x`` decode / ``2.02x`` warm E2E vs. BF16 NoSpec ``TP=8``); opt-in FP8 Block128 via ``args.shared_expert_tp1: true`` reaches ``590.00 tok/s`` (``3.35x`` decode).
- **1x B300 (``configs/lento/b300_1gpu.yaml``)**: Single-GPU CUDA MPS co-location with opt-in ``blackwell_megakernel`` plugin injecting both ``DeployWorkerExtension`` and ``--override-generation-config`` for `PEAR <https://github.com/mit-han-lab/pear>`_ SM103a Persistent Megakernel + DFlash2 SpecSampler execution.

Ultrafast for Lento on eight A800 GPUs
---------------------------------------

The optional ``ultrafast`` backend runs a fixed two-camera LIBERO workload.
It uses BF16, TP8, CUDA graphs, prefix caching and seven DFlash2 draft tokens.
The worker uses expandable allocator segments to fit graph capture within
the runtime's fixed 85% memory limit per device. The standard A800 preset
is unchanged.

Use a Linux host with eight peer-connected A800 80 GB GPUs and a CUDA 13 driver.
Follow the `Ultrafast-Embodied setup instructions <https://github.com/Ultrafast-Embodied/Ultrafast-Embodied/tree/582229304b28c576f6187780c3dbcff95a3f6b34/RUA#2-quick-start>`_
to prepare the host, model weights and LIBERO assets. Set ``VLA_MODELS`` and
``LIBERO_ASSETS`` to absolute paths. The worker sources shell scripts from this
checkout and uses its Python 3.12 environment, bundled model implementations
and compiled kernels. Use a trusted checkout at the revision below.

.. code-block:: bash

   git clone https://github.com/Ultrafast-Embodied/Ultrafast-Embodied.git
   git -C Ultrafast-Embodied checkout 582229304b28c576f6187780c3dbcff95a3f6b34
   export ULTRAFAST_LENTO_ROOT="$PWD/Ultrafast-Embodied/RUA/Lento-1.0"
   bash "$ULTRAFAST_LENTO_ROOT/scripts/run.sh" --check

From the RUAInfer checkout, use the same shell with RUAInfer installed.
Add ``--dry-run`` to inspect the plan without installing GPU dependencies.

.. code-block:: bash

   ruainfer serve -c configs/lento/a800_8gpu_ultrafast.yaml --timeout 900

Wait for ``GET http://127.0.0.1:8080/v1/ruainfer/manifest`` after graph warmup.
One supervised worker serves Planner and Observer on port 26793, Grounder on
28320 and Segmenter on 29324. The three listeners bind to loopback.
Use all four roles together with the native protocol. The worker accepts
single, non-streaming requests, the Lento Python tool and 512-pixel square
camera frames for surface grounding. It does not support ``--harness``, partial
role selection, episode KV eviction, private map RPCs or Planner Preview.
