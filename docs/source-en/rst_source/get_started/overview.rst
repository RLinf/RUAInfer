Overview
==========

**RUAInfer** provides inference infrastructure for multi-agent **Robot-Use-Agent (RUA)** systems such as `RPent <https://github.com/RLinf/RPent>`_.

Design Goals
--------------

1. **Strict Framework Decoupling**: ``ruainfer/`` contains zero ``rpent`` or ``robots`` imports. Upper-level planners, observation loops, and robot controllers connect cleanly via standardized multimodal serving protocols (such as OpenAI-compatible HTTP/REST and binary Role RPC), allowing RUAInfer to be deployed, upgraded, and benchmarked independently.
2. **Pure Role-Based Abstraction (``ModelRole``)**:

   - **Built-in roles**: ``planner``, ``observer``, ``grounder``, ``segmenter``
   - **Reserved extensible roles**: ``am_actor`` (action model / VLA) and ``custom``
   - Wire RPC methods always use role namespaces (``grounder.*``, ``segmenter.*``, ``am_actor.*``, ``custom.*``) rather than model-specific names.

3. **High-Speed Dual-Codec Transport**:

   - Implemented under ``ruainfer/utils/rpc/`` with automatic negotiation between universal ``application/json`` and binary ``application/vnd.ruainfer.msgpack.v1`` (plus optional same-host ``/dev/shm`` shared-memory zero-copy for numpy arrays).
   - Unified pixel coordinates across every schema and adapter: ``point_xy = [x, y]`` (``[col, row]``) and ``box_xyxy = [x1, y1, x2, y2]``.

4. **Multi-Engine & Hardware Acceleration**:

   - Pluggable serving engines: ``vllm`` (default datacenter serving), ``sglang`` (plugin slot), ``strata9`` (edge / on-device engine target), and ``pytorch`` (direct execution).
   - Tuned profiles for **A800 (SM80 BF16)**, **H100 (SM90 BF16/FP8 + Hopper CUDA kernels)**, and **B300 (integrated upstream PEAR SM103a Persistent Megakernel + Four-Six NVFP4 + DFlash2)**, plus placeholder profiles for **RTX 4090** and **Domestic GPUs** (``TBD``).
   - Generic CUDA MPS management (``ruainfer/orchestrator/mps.py``) configurable per endpoint YAML (enabled by default on 1-GPU B300).

RUA-Native Infrastructure Capabilities
--------------------------------------

.. list-table::
   :header-rows: 1

   * - Capability
     - Status
     - Description
   * - Role Abstraction (``ModelRole``)
     - **Implemented**
     - ``planner``, ``observer``, ``grounder``, ``segmenter``, ``am_actor``, ``custom``
   * - Ingress Media Pipeline (``ruainfer/media/``)
     - **Implemented**
     - Zero-copy SHM & server-side decode/resize/compress with SHA-256 LRU dedup
   * - Session Observation Ring Buffer (``ruainfer/session/``)
     - **Implemented**
     - Upload-once ``ruainfer://frame/<id>`` cross-role reuse & temporal sliding window
   * - Request Abort & Stale-Drop (``supersede_group``)
     - **Implemented**
     - Session abort endpoints + ingress HTTP ``409`` stale rejection & active cancellation
   * - Episode KV Cache Eviction
     - **Implemented**
     - Turn-end & session-end KV cleanup (``/v1/ruainfer/evict``, ``/sessions/{id}/evict``)
   * - Multi-Engine & Hardware Kernels + CUDA MPS
     - **Implemented**
     - ``vllm``, ``sglang``, ``strata9``, ``pytorch``; SM80/SM90/SM103a kernels (unmeasured targets ``TBD``)
   * - SLO-Aware Multi-Agent Priority Preemption
     - **Planned**
     - Active batch-slot preemption across ``am_actor > observer > grounder > planner``
   * - Cloud-Edge Hybrid Routing (``vLLM/SGLang`` x ``Strata9``)
     - **Planned**
     - Adaptive offload and local edge fallback across onboard and cluster nodes
   * - Deterministic Episode Telemetry Replay
     - **Planned**
     - Reproducible trace replay keyed by ``episode_id`` / ``observation_id``

Acknowledgements & References
-----------------------------

RUAInfer clearly distinguishes upstream open-source research components from RUAInfer's own engineering: ``ruainfer/engines/kernels/sm103_blackwell/`` and ``ruainfer/engines/kernels/sm120_rtx/`` directly integrate and adapt Blackwell SM103a/SM120 persistent megakernels from **PEAR** (`mit-han-lab/pear <https://github.com/mit-han-lab/pear>`_, Apache-2.0), **RPent**, **vLLM**, **SGLang**, **Strata9** (edge inference engine target), **DFlash / DFlash2**, **Four-Six**, **FlashInfer**, and upstream foundation models (**Qwen3.8**, **Molmo 2**, **FastSAM**, **SigLIP 2**, and **SAM 3**). See ``NOTICE`` and ``CITATION.cff`` at the repository root.
