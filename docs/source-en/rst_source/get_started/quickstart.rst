Quick Start
=============

1. Check Hardware & Backends
------------------------------

.. code-block:: bash

   ruainfer doctor

2. Export Quantized Weights (Optional, B300 NVFP4)
----------------------------------------------------

For single-GPU B300 deployments, use the exporter scripts in ``scripts/quantize/`` to export Four-Six NVFP4 + static FP8 weights:

.. code-block:: bash

   python scripts/quantize/export_qwen38_nvfp4.py \
     --src /path/to/Qwen3.8-27B \
     --dst /path/to/Qwen3.8-27B-NVFP4

3. Serve the ``Lento`` Stack
------------------------------

Launch all four built-in roles (``planner``, ``observer``, ``grounder``, ``segmenter``) behind the discovery gateway (``http://127.0.0.1:8080`` by default):

.. code-block:: bash

   # 1x B300 (CUDA MPS enabled by default)
   ruainfer serve --config configs/lento/b300_1gpu.yaml

   # 8x H100
   ruainfer serve --config configs/lento/h100_8gpu.yaml

   # 8x A800
   ruainfer serve --config configs/lento/a800_8gpu.yaml

4. Connect from RPent or Standalone Python
--------------------------------------------

Connecting RPent
~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   # Mode 1: Auto-discover all roles via GET /v1/ruainfer/manifest
   rpent --robot libero --planner stateless --ruainfer-url http://127.0.0.1:8080

   # Mode 2: Direct per-role URLs (no RUAInfer gateway required)
   rpent --robot libero --planner stateless \
     --planner-url http://127.0.0.1:26793/v1 \
     --observer-url http://127.0.0.1:26793/v1 \
     --grounder-url http://127.0.0.1:28320 \
     --segmenter-url http://127.0.0.1:29324

   # Mode 3: Manifest discovery + per-role override
   rpent --robot libero --planner stateless \
     --ruainfer-url http://127.0.0.1:8080 \
     --observer-url http://127.0.0.1:18001/v1

Legacy ``POST /call`` compatibility (``--harness rpent``, targeting ``RLinf/RPent#479``):

.. code-block:: bash

   # 1. Start RUAInfer (serves role ports only; check ports via `ruainfer status`)
   ruainfer serve --harness rpent --config configs/lento/b300_1gpu.yaml

   # 2. Run RPent and pass those role URLs to RPent's own client flags
   rpent --robot libero --planner flash \
     --molmo-endpoint http://127.0.0.1:<grounder_port> \
     --sam3-endpoint http://127.0.0.1:<segmenter_port>

Standalone Python SDK (``ruainfer.connect()``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   import ruainfer

   with ruainfer.connect("http://127.0.0.1:8080") as rua:
       planner_base_url = rua.endpoints.planner.base_url
       ref = rua.shm.put_rgb(np.zeros((512, 512, 3), dtype=np.uint8))

       ground_res = rua.endpoints.grounder.ground(ref, query="the black bowl on the table")
       if ground_res.found and ground_res.point_xy is not None:
           seg_res = rua.endpoints.segmenter.segment(ref, point_xy=ground_res.point_xy)
           print(planner_base_url, ground_res.point_xy, seg_res.boxes_xyxy)

Build a Standalone Tool-Calling Robot-Use-Agent
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

See ``examples/minimal_harness.py`` for a minimal v3 Function-Calling Robot-Use-Agent loop using ``ruainfer.connect()`` and zero-copy ``/dev/shm`` frames where an OpenAI ``planner`` dispatches ``locate_object`` (via ``grounder`` + ``segmenter``) and robot ``grasp`` / ``place`` actuators:

.. code-block:: bash

   # Run the 4-turn pick-and-place tool-calling simulation on CPU
   python examples/minimal_harness.py --sim-only

   # Connect to live GPU services launched with ruainfer serve
   python examples/minimal_harness.py --gateway-url http://127.0.0.1:8080
