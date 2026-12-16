Serving Interfaces & Role Contracts
=====================================

.. image:: ../../../../assets/architecture.png
   :alt: RUAInfer Architecture
   :align: center

RUAInfer defines a clean serving boundary between GPU inference gateways (``ruainfer``) and any external agent or robot runtime (such as ``RPent`` or standalone Python clients).

1. Six Pure Model Roles (``ModelRole``)
-----------------------------------------

.. list-table::
   :header-rows: 1

   * - Role
     - Protocol
     - Purpose
     - Status
   * - ``planner``
     - ``openai_http``
     - Multimodal code/action planner LLM/VLM
     - Built-in
   * - ``observer``
     - ``openai_http``
     - High-frequency async monitor & verifier VLM
     - Built-in
   * - ``grounder``
     - ``role_rpc``
     - Visual pixel/surface grounding (``ground``, ``verify``)
     - Built-in
   * - ``segmenter``
     - ``role_rpc``
     - Multi-frame semantic perception & mask segmentation (``perceive``, ``segment``)
     - Built-in
   * - ``am_actor``
     - ``role_rpc``
     - Action model / VLA policy inference (``act``, ``reset``)
     - Reserved
   * - ``custom``
     - ``role_rpc``
     - Custom user-defined inference capability (``invoke``)
     - Reserved

.. note::

   Legacy model-specific namespaces (``molmo.*``, ``fast_perception.*``, ``sam3.*``) are not part of RUAInfer serving interfaces.

2. Service Discovery (``GET /v1/ruainfer/manifest``)
------------------------------------------------------

A running RUAInfer gateway exposes ``GET /v1/ruainfer/manifest`` returning ``StackManifest`` JSON:

.. code-block:: json

   {
     "protocol_version": "1.0",
     "stack": "lento",
     "hardware": "b300",
     "roles": {
       "planner": {
         "url": "http://127.0.0.1:33710/v1",
         "protocol": "openai_http",
         "model_id": "Qwen3.8-27B-r32-NVFP4",
         "capabilities": ["chat_completions", "tool_calling", "vision", "kv_eviction"]
       },
       "grounder": {
         "url": "http://127.0.0.1:28320",
         "protocol": "role_rpc",
         "model_id": "Molmo2-8B-NVFP4",
         "capabilities": ["ground", "ground_surface", "verify", "point_xy"]
       }
     }
   }

3. Multimodal Chat / Completion Roles (``planner``, ``observer``)
-------------------------------------------------------------------

- Standardized multimodal HTTP endpoints (OpenAI-compatible REST example): ``POST /v1/chat/completions``, ``POST /v1/completions``, ``GET /v1/models``, ``GET /health``.
- Native OpenAI server process supervision (direct connection via ``rua.endpoints.planner.base_url`` with client-disconnect abort and automatic LRU prefix caching); gateway control plane stays strictly lightweight (``GET /v1/ruainfer/manifest``, ``GET /health``, ``GET /v1/ruainfer/metrics``, ``POST /v1/admin/shutdown``).

.. warning::

   When calling OpenAI-compatible ``planner`` or ``observer`` endpoints backed by vLLM or SGLang with forced tool calling (for example, named ``tool_choice={"type": "function", "function": {"name": "..."}}``, ``tool_choice="required"``, or strict structured outputs), the serving engine compiles the tool parameter JSON Schema into a constrained-decoding grammar / FSM (such as ``xgrammar``).

   Avoid large string ``maxLength`` bounds (such as ``"maxLength": 65536`` on free-form code or text arguments) inside tool parameter JSON Schemas, as large character-length constraints cause severe per-token decode slowdowns on longer tool outputs. Keep tool parameter schemas lightweight (for example ``{"type": "string", "minLength": 1}`` without large ``maxLength``) and enforce exact byte or length limits on the client side after parsing, or use ``tool_choice="auto"`` with a configured ``tool_call_parser`` when grammar-enforced tool selection is not required.

4. Role RPC Endpoints (``grounder.*``, ``segmenter.*``, ``am_actor.*``, ``custom.*``)
---------------------------------------------------------------------------------------

Implemented in ``ruainfer/utils/rpc/`` (``codec.py`` and ``rpc.py``) and ``ruainfer/protocol/schemas.py``:

- Endpoints: ``GET /health`` and ``POST /rpc`` (also accepts ``POST /``).
- Envelope: request ``{"method": "<role>.<op>", "kwargs": {...}}`` -> response ``{"result": ...}`` or ``{"error": {"code": "...", "message": "..."}}``.
- **Dual-Codec Negotiation**:

  - ``application/json``: Universal fallback compatible with any HTTP service.
  - ``application/vnd.ruainfer.msgpack.v1``: Binary MessagePack with lossless ndarray sentinel (``{"__ndarray__": true, "shape": [...], "dtype": "...", "data": <bytes>}``) and optional same-host POSIX ``/dev/shm`` zero-copy handles (``{"__shm__": true, "name": "...", "shape": [...], "dtype": "..."}``).

- **Unified Pixel Convention**:

  - ``point_xy = [x, y]`` (``[col, row]``)
  - ``box_xyxy = [x1, y1, x2, y2]``

Standard RPC Methods
~~~~~~~~~~~~~~~~~~~~~~

- ``grounder``: ``grounder.describe``, ``grounder.ground(image, query, mode="point")``, ``grounder.verify(image, query, point_xy)``
- ``segmenter``: ``segmenter.describe``, ``segmenter.perceive(observation_id, frames)``, ``segmenter.segment(image, text_prompt=None, point_xy=None, box_xyxy=None, min_score=0.2)``
- ``am_actor``: ``am_actor.describe``, ``am_actor.act(observation, instruction="", session_id=None)``, ``am_actor.reset(session_id=None)``
- ``custom``: ``custom.describe``, ``custom.invoke(action, payload=None)``
