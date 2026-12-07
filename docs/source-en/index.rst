.. _home:

Welcome to RUAInfer
===================

.. image:: ../../assets/ruainfer_logo.png
   :alt: RUAInfer
   :class: ruainfer-home-logo

**RUAInfer** is an embodied-native inference infrastructure built for next-generation multi-agent **Robot Use Agent (RUA)** systems such as `RPent <https://github.com/RLinf/RPent>`_. Sitting cleanly between upper-layer RUA frameworks and general-purpose serving engines (**vLLM**, **SGLang**, and edge runtimes like **Strata9**), it decouples robot control loops and agent planning from GPU serving to provide a unified, role-oriented runtime for real-time closed-loop execution.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Quick Start
      :link: rst_source/get_started/quickstart
      :link-type: doc

      Serve the ``lento`` stack and connect from RPent or the Python SDK.

   .. grid-item-card:: Introduction to RUAInfer
      :link: rst_source/get_started/overview
      :link-type: doc

      Understand the ecosystem positioning, role abstraction, and core principles.

   .. grid-item-card:: Serving Interfaces & Roles
      :link: rst_source/architecture/protocol
      :link-type: doc

      Explore the six ``ModelRole`` contracts, OpenAI HTTP, and Role RPC.

   .. grid-item-card:: Stacks, Engines & MPS
      :link: rst_source/architecture/stacks
      :link-type: doc

      Learn how ``RUAStack``, pluggable engines, and CUDA MPS co-location work.

   .. grid-item-card:: Hardware & Benchmarks
      :link: rst_source/benchmarks/index
      :link-type: doc

      Compare A800, H100, and 1× B300 throughput, latency, and E2E results.

   .. grid-item-card:: Contributing & Testing
      :link: rst_source/development/contributing
      :link-type: doc

      Run unit tests, layout boundary checks, Ruff checks, and Sphinx builds.

See :doc:`Installation <rst_source/get_started/installation>` for CPU/GPU setup, or inspect :doc:`Hardware Profiles & Kernels <rst_source/hardware/index>` for per-architecture optimizations.

.. container:: ruainfer-home-demos

   .. rubric:: Closed-Loop Demos

   .. grid:: 1 1 2 2
      :gutter: 3

      .. grid-item-card:: Real-World: Sync vs. Async
         :class-card: ruainfer-demo-card

         .. image:: ../../assets/demo_real_compare.gif
            :alt: Real-World Sync vs Async Comparison

         Sync Baseline (No Observer, **33.5s**) vs. Async RUAInfer + Observer (**17.6s**).

      .. grid-item-card:: Simulation (LIBERO-Dynamic)
         :class-card: ruainfer-demo-card

         .. image:: ../../assets/demo_sim_compare.gif
            :alt: Simulation Sync vs Async Comparison

         Sim Sync (No Observer, **23.2s**) vs. Sim Async + Observer (**15.3s**).

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: Get Started

   Overview <rst_source/get_started/overview>
   Installation <rst_source/get_started/installation>
   Quick Start <rst_source/get_started/quickstart>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: Architecture

   Serving Interfaces & Role Contracts <rst_source/architecture/protocol>
   Stacks, Engines & MPS <rst_source/architecture/stacks>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: Hardware & Benchmarks

   Hardware Profiles & Kernels <rst_source/hardware/index>
   Verified Benchmarks & Pending Checklist <rst_source/benchmarks/index>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: Development

   Contributing & Testing <rst_source/development/contributing>
