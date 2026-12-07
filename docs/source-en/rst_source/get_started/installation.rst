Installation
==============

RUAInfer separates its lightweight CPU-only core and client SDK from heavy GPU serving runtimes (``vllm``, ``sglang``, ``torch``).

CPU Client & Development Environment
--------------------------------------

Core dependencies (``httpx``, ``msgpack``, ``numpy``, ``PyYAML``, ``pydantic``) install on any CPU machine without CUDA:

.. code-block:: bash

   git clone https://github.com/RLinf/RUAInfer.git
   cd RUAInfer
   ./ruainfer-install.sh --venv .venv
   source .venv/bin/activate

To include development tools (``pytest``, ``ruff``) or Sphinx documentation dependencies:

.. code-block:: bash

   ./ruainfer-install.sh --venv .venv-dev --extras dev,docs

GPU Serving Environments
--------------------------

On GPU serving hosts, install the serving extra or use the hardware-specific bootstrap scripts under ``scripts/env_setup/``:

.. code-block:: bash

   # Option A: uv install with vLLM extra
   ./ruainfer-install.sh --venv .venv-vllm --extras vllm

   # Option B: hardware-tuned setup scripts
   bash scripts/env_setup/setup_a800.sh   # 8x A800 (SM80)
   bash scripts/env_setup/setup_h100.sh   # 8x H100 (SM90)
   bash scripts/env_setup/setup_b300.sh   # 1x B300 (SM103a)

Verify installation and detected hardware:

.. code-block:: bash

   ruainfer doctor
