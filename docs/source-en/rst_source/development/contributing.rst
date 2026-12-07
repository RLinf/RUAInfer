Contributing & Testing
========================

See the repository `CONTRIBUTING.md <https://github.com/RLinf/RUAInfer/blob/main/CONTRIBUTING.md>`_ for full workflow details.

Required Offline CPU Checks
-----------------------------

.. code-block:: bash

   # Layout, import-boundary (zero rpent/robots imports, zero legacy RPC strings), and CPY001 checks
   ./tests/tooling/run.sh layout

   # Full CPU unit tests
   pytest tests/unit_tests -v

   # Ruff lint & format
   pre-commit run --all-files

Documentation Build Check
---------------------------

.. code-block:: bash

   sphinx-build -b html -E -N -W --keep-going docs/source-en docs/build/html-en
   sphinx-build -b html -E -N -W --keep-going docs/source-zh docs/build/html-zh
