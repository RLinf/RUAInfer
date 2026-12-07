# End-to-End Embodied Benchmarks

Decoupled E2E evaluation runners connecting an external embodied agent client
(e.g., `RPent`) to a live `RUAInfer` deployment via `RUAInfer Protocol v1`
(`GET /v1/ruainfer/manifest`).

- `run_e2e_suite.py`: Validates `RUAInfer` manifest & role health, executes a
  configured external runner command with `--ruainfer-url` / role URLs, and
  aggregates episode metrics.
- `summarize_e2e.py`: Summarizes archived E2E JSON files under
  `benchmarks/results/e2e/`.
