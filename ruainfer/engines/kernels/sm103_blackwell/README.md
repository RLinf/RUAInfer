# Blackwell (SM103a / SM120) Megakernels & Four-Six Quantization (`sm103_blackwell`)

Self-contained persistent decode/speculative megakernels and Four-Six adaptive
NVFP4 (`M=4` vs `M=6` per-block MSE selection) + static FP8 quantization helpers
for NVIDIA Blackwell (`sm_103a` B300/B200) and RTX Blackwell (`sm_120` RTX 5090 /
RTX PRO 6000).

## Layout

- `blackwell/nvfp4/`: SM103a NVFP4+FP8 persistent decode megakernel + fused DFlash2 draft kernel (`csrc/`, `draft/`, `extension.py`, `runner.py`, `schedule.py`, `step.py`)
- `blackwell/bf16/`: SM103a BF16 persistent decode megakernel + fused DFlash2 draft kernel
- `blackwell/common/`: Shared SM103a FlashInfer GDN / MRoPE / logprobs / step helpers
- `rtx_blackwell/nvfp4/`: SM120 RTX 5090 & RTX PRO 6000 NVFP4 megakernels
- `deploy_kernels.py`, `worker_extension.py`, `memory_plan.py`, `cuda_extension.py`: vLLM `0.28.0` worker extension (`DeployWorkerExtension`) and JIT extension builder
- `foursix_quant.py`: Pure-PyTorch (lazy-imported) Four-Six NVFP4 (`group_size=16`) & static FP8 quantization helpers + ModelOpt 0.48 `MIXED_PRECISION` config builder

## Activation

Set `RUAINFER_BLACKWELL_KERNELS=ruainfer.engines.kernels.sm103_blackwell.deploy_kernels.Qwen3_5DeployKernels`
and pass `--worker-extension-cls ruainfer.engines.kernels.sm103_blackwell.worker_extension.DeployWorkerExtension`
to vLLM (`max_num_seqs=1`, `tp=1`, non-eager, DFlash2 enabled).
