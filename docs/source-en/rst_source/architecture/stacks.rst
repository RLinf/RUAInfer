Config, Plugins, Engines & CUDA MPS
=====================================

Strict v3 Configuration & Pure-YAML Presets
---------------------------------------------

RUAInfer v3 deploys multi-endpoint topologies using strict Pydantic v2 configuration (``ruainfer/config/``) built around four concepts: **Role**, **Endpoint**, **Process**, and **Binding**:

- ``configs/lento/`` (``b300_1gpu.yaml``, ``h100_8gpu.yaml``, ``a800_8gpu.yaml``): Pure-YAML ``lento`` topology presets binding ``planner`` and ``observer`` (shared or split endpoints), ``grounder`` (Molmo2-8B), and ``segmenter`` (FastSAM-x + SigLIP2 or SAM3).
- ``configs/rua_r1/`` (``h100_8gpu_sglang_dflash2.yaml``): Standalone RUA-R1 SGLang ``0.5.22`` + ``DFlash2`` (``TP=8``) H100 preset binding ``planner`` and ``observer`` to ``Qwen3.8-27B`` with ``fa3``, ``extra_buffer_lazy`` Radix cache, and NCCL NVLS.
- ``ruainfer/config/``: Strict ``extra="forbid"`` schemas (``RUAInferConfig``, ``EndpointConfig``, ``RoleBinding``) and the pure, deterministic ``build_deployment_plan()`` planner.
- ``ruainfer/plugins/``: Opt-in endpoint optimization plugins (``blackwell_megakernel``, ``hopper_fused``, ``molmo_point_ngram``) with explicit preflight checks and CLI/env injection.

Model Adapters & Endpoint Runtimes
------------------------------------

- **Endpoint Runtimes (``ruainfer/endpoint/`` & ``ruainfer/engines/``)**:

  - Native OpenAI servers (``backend: vllm | sglang``) supervised directly as independent process groups (``start_new_session=True``).
  - Role Workers (``backend: role_worker``, ``ruainfer/endpoint/role_worker.py``) hosting typed RPC gateways + ``ModelAdapter`` instances over ``vllm`` or ``pytorch``.
- **Model Adapters (``ruainfer/models/``)**: ``qwen_vlm.py``, ``molmo/``, ``perception_common.py``, ``fast_perception.py``, ``sam3.py``, and ``_template.py``.

Orchestrator & Generic CUDA MPS
---------------------------------

``ruainfer/orchestrator/`` manages multi-process lifecycle and co-location:

- ``launcher.py``: Builds ``DeploymentPlan`` from strict YAML, launches endpoint process groups, persists state files, and serves ``GET /v1/ruainfer/manifest`` + ``POST /v1/admin/shutdown``.
- ``supervisor.py``: Enforces short ``TMPDIR`` / ``VLLM_RPC_BASE_PATH`` paths (avoiding the 108-byte Unix socket limit), parent-watch heartbeats, and ``os.killpg`` process-group teardown.
- ``mps.py``: **Generic NVIDIA CUDA MPS manager** across NVIDIA GPUs, controlled per-endpoint via ``mps.enabled`` and ``mps.active_thread_percentage``.
- ``metrics.py``: Per-role latency, token, and VRAM telemetry exposed via ``GET /v1/ruainfer/metrics``.
