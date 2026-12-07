# Inference Microbenchmarks

Standalone role-based inference microbenchmarks for RUAInfer Protocol v1:

- `bench_planner.py`: Streaming TTFT, ITL, TPOT, concurrent throughput, and tool-call AST parity against the `planner` (or `observer`) OpenAI HTTP endpoint.
- `bench_perception.py`: Cold/cached single- and dual-camera latency against `grounder.*` and `segmenter.*` role RPC endpoints over `application/json` or `application/vnd.ruainfer.msgpack.v1`.
- `summarize_results.py`: Summarizes archived hardware benchmark JSONs under `benchmarks/results/{a800,h100,b300}/`.

## Usage

```bash
python benchmarks/inference/bench_planner.py --ruainfer-url http://127.0.0.1:8080 --runs 10
python benchmarks/inference/bench_perception.py --ruainfer-url http://127.0.0.1:8080 --service both --codec msgpack
python benchmarks/inference/summarize_results.py
```
