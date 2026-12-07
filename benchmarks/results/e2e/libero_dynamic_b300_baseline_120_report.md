# RPent Async vs Official LIBERO-Dynamic (`arXiv:2610.24579`) Comparison

> **Scope note**: Official paper tables evaluate the shared 1,800-episode dynamic population (`40 tasks x L1/L2/L3 x 5 trajectories x 3 speeds`, `max_steps=600`). RPent Async evaluates `40 tasks x L1 x traj00 x {0.03, 0.06, 0.09 m/s}` (`120 episodes`) under official continuous measured inference latency physics with `max_steps=2000`, reporting **`SR@600`** (strict official step budget), **`SR@1000`**, and **`SR@2000`** (extended budget).

## 1. Cross-Model Comparison (Pretrained Policies vs RPent Async)

| Model / System | Horizon `K*` / Mode | Population | 0.03 m/s SR | 0.06 m/s SR | 0.09 m/s SR | Overall SR |
|---|---|---:|---:|---:|---:|---:|
| **RPent Async (`SR@600`, strict)** | step <= 600 | 120 (L1, traj00) | 7.50% (3/40) | 5.00% (2/40) | 10.00% (4/40) | **7.50%** (9/120) |
| **RPent Async (`SR@1000`)** | step <= 1000 | 120 (L1, traj00) | 20.00% (8/40) | 7.50% (3/40) | 20.00% (8/40) | **15.83%** (19/120) |
| **RPent Async (`SR@2000`, extended)** | step <= 2000 | 120 (L1, traj00) | 27.50% (11/40) | 30.00% (12/40) | 35.00% (14/40) | **30.83%** (37/120) |
| Pi0.5 JAX (paper) | K=4 | 1800 | 64.83% | 57.50% | 51.17% | 57.83% |
| FastWAM-Joint (paper) | K=8 | 1800 | 49.33% | 39.50% | 33.00% | 40.61% |
| VLA-JEPA (paper) | K=4 | 1800 | 41.00% | 37.50% | 28.67% | 35.72% |
| FastWAM (paper) | K=8 | 1800 | 34.17% | 32.50% | 29.50% | 32.06% |
| Pi0 JAX (paper) | K=8 | 1800 | 36.17% | 32.67% | 25.67% | 31.50% |
| OpenVLA-OFT (paper) | K=4 | 1800 | 34.33% | 26.83% | 20.67% | 27.28% |

## 2. Official Execution Strategy Baselines (Pi0.5 PyTorch in `arXiv:2610.24579`)

| Strategy | `K` | Latency (ms) | 0.03 m/s SR | 0.06 m/s SR | 0.09 m/s SR | Overall SR |
|---|---:|---:|---:|---:|---:|---:|
| VLASH continuous-world | 4 | 104.0 | 65.67% | 54.67% | 46.00% | 55.44% |
| Sync zero latency | 8 | 0.0 | 57.67% | 49.83% | 43.67% | 50.39% |
| Async | 6 | 147.2 | 55.67% | 45.17% | 44.33% | 48.39% |
| Sync | 10 | 147.2 | 48.67% | 42.50% | 38.00% | 43.06% |
| RTC fixed_10 | 16 | 169.8 | 44.67% | 38.33% | 30.50% | 37.83% |

## 3. RPent Async Per-Suite Breakdown (`SR@600` / `SR@1000` / `SR@2000`)

| Suite | 0.03 m/s | 0.06 m/s | 0.09 m/s | SR@600 | SR@1000 | SR@2000 |
|---|---:|---:|---:|---:|---:|---:|
| `libero_spatial` | 0.0/30.0/50.0% | 10.0/10.0/50.0% | 30.0/40.0/40.0% | 13.33% (4/30) | 26.67% (8/30) | 46.67% (14/30) |
| `libero_object` | 0.0/20.0/30.0% | 0.0/10.0/40.0% | 0.0/20.0/50.0% | 0.00% (0/30) | 16.67% (5/30) | 40.00% (12/30) |
| `libero_goal` | 30.0/30.0/30.0% | 10.0/10.0/20.0% | 10.0/20.0/50.0% | 16.67% (5/30) | 20.00% (6/30) | 33.33% (10/30) |
| `libero_10` | 0.0/0.0/0.0% | 0.0/0.0/10.0% | 0.0/0.0/0.0% | 0.00% (0/30) | 0.00% (0/30) | 3.33% (1/30) |

## 4. RPent Async Execution & Observer Telemetry

- Completed episodes: `120/120` (`status_error=0`)
- Mean / median simulated client latency held per episode: `43.9997s` / `44.5393s`
- Mean Coder wall time per episode: `46.6165s`; Mean Observer latency: `0.1724s`
- Observer calls: `54428` ok, `0` errors, `307` stale, `750` interrupts
- Mean control steps: `1688.525`, Mean cells: `31.125`, Mean episode wall time: `224.099s`
