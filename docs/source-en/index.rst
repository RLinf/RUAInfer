RUAInfer Documentation
========================

**RUAInfer** delivers optimal embodied inference solutions for next-generation multi-agent **Robot Use Agent (RUA)** systems such as `RPent <https://github.com/RLinf/RPent>`_.

`简体中文文档 <../zh/index.html>`_

.. list-table::
   :widths: 54 46
   :align: center

   * - .. figure:: ../../assets/demo_real_compare.gif
          :alt: Real-World Sync vs Async Comparison
          :width: 100%

          **Real-World**: Sync (No Observer, 33.5s) vs. Async (RUAInfer + Observer, 17.6s)
     - .. figure:: ../../assets/demo_sim_compare.gif
          :alt: Simulation Sync vs Async Comparison
          :width: 100%

          **Simulation (LIBERO-Dynamic)**: Sync (No Observer, 23.2s) vs. Async (RUAInfer + Observer, 15.3s)

.. toctree::
   :maxdepth: 2
   :caption: Get Started

   Overview <rst_source/get_started/overview>
   Installation <rst_source/get_started/installation>
   Quick Start <rst_source/get_started/quickstart>

.. toctree::
   :maxdepth: 2
   :caption: Architecture

   Serving Interfaces & Role Contracts <rst_source/architecture/protocol>
   Stacks, Engines & MPS <rst_source/architecture/stacks>

.. toctree::
   :maxdepth: 2
   :caption: Hardware & Benchmarks

   Hardware Profiles & Kernels <rst_source/hardware/index>
   Verified Benchmarks & Pending Checklist <rst_source/benchmarks/index>

.. toctree::
   :maxdepth: 2
   :caption: Development

   Contributing & Testing <rst_source/development/contributing>
