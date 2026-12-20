# vLLM 0.28.0 Patches for RUAInfer

## `hybrid_dflash_prefix_cache.patch`

Fixes hybrid Mamba + FullAttention + DFlash/DFlash2 prefix-caching issues on vLLM `0.28.0`:

1. **Preserve Mamba-aligned block size for DFlash SWA layers** (`vllm/v1/core/kv_cache_utils.py`):
   In `unify_kv_cache_spec_page_size`, pad `SlidingWindowSpec` layers via `page_size_padded` when Mamba layers are present and `indexes_kv_by_block_stride` is supported, keeping `scheduler_block_size == hash_block_size` (e.g., `416` instead of `832`).
2. **Avoid EAGLE last-block drop for DFlash** (`vllm/config/speculative.py`, `vllm/v1/core/sched/scheduler.py`):
   Add `SpeculativeConfig.needs_eagle_block_drop()` (`use_eagle() and not use_dflash()`) so DFlash keeps `num_prefill_lookahead = 1` without dropping the last cached prefix block.
3. **Align `_mamba_block_aligned_split` to `scheduler_block_size`** (`vllm/v1/core/sched/scheduler.py`):
   Use `self.block_size` and `self.drop_eagle_block` so Mamba `align` checkpoints always match prefix-cache lookup alignment.
4. **Prevent Marconi `shared_prefix_boundary` livelock** (`vllm/v1/core/kv_cache_coordinator.py`):
   Compute `num_uncached_common_prefix_tokens` from `min(h for h in max_group_hit if h > hit_length)` rather than a single group's un-capped hit.

## Usage

```bash
./scripts/env_setup/apply_vllm_patches.sh /path/to/venv/bin/python
```
