## Description

<!-- Summarize the motivation and changes (serving engine, kernels, role gateway, stack, or docs). -->

## Verification

- [ ] `./tests/tooling/run.sh layout`
- [ ] `ruff check --preview .` and `ruff format --check .`
- [ ] `pytest tests/unit_tests -q`
- [ ] `sphinx-build -b html -E -N -W --keep-going docs/source-en ...` and `docs/source-zh ...` (if docs/README changed)
- [ ] Hardware / GPU benchmark results archived under `benchmarks/results/` (if applicable, or `Not needed`)
