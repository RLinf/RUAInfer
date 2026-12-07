开发规范与测试
================

完整贡献流程见仓库根目录 `CONTRIBUTING_zh.md <https://github.com/RLinf/RUAInfer/blob/main/CONTRIBUTING_zh.md>`_。

离线 CPU 必跑检查
-------------------

.. code-block:: bash

   # 检查仓库目录结构、导入边界（零 rpent/robots 导入、零旧协议名）与 CPY001 版权头
   ./tests/tooling/run.sh layout

   # 运行全量 CPU 单元测试
   pytest tests/unit_tests -v

   # 运行 Ruff 格式化与 lint 检查
   pre-commit run --all-files

双语文档构建检查
------------------

.. code-block:: bash

   sphinx-build -b html -E -N -W --keep-going docs/source-en docs/build/html-en
   sphinx-build -b html -E -N -W --keep-going docs/source-zh docs/build/html-zh
