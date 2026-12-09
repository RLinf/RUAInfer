Stacks, Engines & CUDA MPS
============================

Pluggable ``RUAStack`` Architecture
-------------------------------------

RUAInfer organizes multi-model deployments through ``RUAStack`` definitions (``ruainfer/stacks/``):

- ``lento`` (``ruainfer/stacks/lento.py``, configs under ``configs/stacks/lento/``): The first production ``RUAStack``, wiring ``planner`` (Qwen3.8-27B), ``observer`` (Qwen3.8-27B, shared or dedicated), ``grounder`` (Molmo2-8B), and ``segmenter`` (FastSAM-x + SigLIP2 default, or SAM3).
- ``_template`` (``ruainfer/stacks/_template.py``, ``configs/stacks/_template/stack.yaml``): Starter template demonstrating how future RUA frameworks plug in ``am_actor`` and ``custom`` roles.

Model Adapters & Engine Backends
----------------------------------

- **Model Adapters (``ruainfer/models/``)**: ``qwen_vlm.py``, ``molmo/``, ``perception_common.py``, ``fast_perception.py``, ``sam3.py``, and ``_template.py``. Adapters translate pure role payloads (``[x, y]``, ``[x1, y1, x2, y2]``) to underlying model inputs without leaking model-specific names or inverted coordinates.
- **Engine Backends (``ruainfer/engines/``)**:

  - ``vllm`` (``ruainfer/engines/vllm/``): Default production serving engine across A800, H100, and B300 (DFlash2, MTP1/3/5, ``point_ngram``, ``AsyncLLM``, ``runner="pooling"``, CUDA Graph hooks).
  - ``sglang`` (``ruainfer/engines/sglang/``): Pluggable ``EngineBackend`` slot (benchmarks ``TBD``).
  - ``strata9``: Edge / on-device inference engine target (planned integration alongside datacenter backends).
  - ``pytorch`` (``ruainfer/engines/pytorch/``): Direct PyTorch execution slot for standalone and custom adapters.

Orchestrator & Generic CUDA MPS
---------------------------------

``ruainfer/orchestrator/`` manages multi-process lifecycle and co-location:

- ``launcher.py``: Resolves stack + hardware configs, starts per-role services, and serves ``GET /v1/ruainfer/manifest``.
- ``supervisor.py``: Enforces short ``TMPDIR`` / ``VLLM_RPC_BASE_PATH`` paths (avoiding the 108-byte Unix socket limit), parent-watch heartbeats, and clean shutdown.
- ``mps.py``: **Generic NVIDIA CUDA MPS manager** across NVIDIA GPUs (A800, H100, B300, RTX 4090, etc.), controlled via ``hardware.mps.enabled`` and per-model ``mps_thread_percentage``. Enabled by default on 1-GPU B300 (``configs/hardware/b300.yaml``), disabled by default on 8-GPU A800/H100.
- **``eviction.py`` & ``metrics.py``**: Turn-end KV eviction relay and per-role latency/VRAM telemetry.
