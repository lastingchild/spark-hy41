# Session 2026-12-27: Wave 18 Phase 4 — Zero-Quant-Launch SM121 Prefill Rearchitecture

## 1. Objective

Implement **Wave 18 Phase 4 (`wave18.4`)** on top of `wave18.3` (`3b6ebb5`):
GB10 `SM121a` silicon microbenchmarks showed that dynamic FP8 quantization launches and
`> 24 MiB` intermediate activation DRAM round-trips exceed the Tensor Core savings below the
`~716 FLOPs/Byte` ridge point. Wave 18.4 removes those quantize launches and round-trips from
prefill: **In-CTA SMEM sparse W8A8 (P1)**, **register-direct PTPC FP8 `mrope_norm` + slab-merged
Indexer (P2)**, and **fused Dual-Transport RS finish -> LatentUp W8A8 (P3)**.

## 2. Implementation Map

### W18.4-P1 — In-CTA SMEM single-pass Sparse W_UK/W_UV W8A8 + WIN_M=384 L2 pinning

- `csrc/hy41_sm121_ops.cu`:
  - `mla_uv_w8a8_smem_bm32_bn256_hy41_kernel` (`__launch_bounds__(256, 2)`, static SMEM
    `42,112 B = 41.125 KiB`: `smA[16][32][2]`, `smW[3][256][2]`, `smScaleA[32]`,
    `smScaleW[256]`): 256 threads, `r = tx >> 3`, `sub = tx & 7`, 1.00x BF16 load into
    `uint4 x_reg[8]`, barrier-free 3-step warp-shuffle PTPC quantization, 3-stage `cp.async`
    weight pipeline, `#pragma unroll 1` K loop, `__launch_bounds__(256, 2)` and 32-bank
    `aq ^ ((r >> 2) & 1)` swizzle.
  - `mla_uk_w8a8_smem_bm32_bn256_hy41_kernel` (`31,872 B = 31.125 KiB`): K=192 = 6 x BK=32;
    `sub in 6..7` participate as neutral shfl lanes; fused `q_pe` `[192:256] -> out[512:576]`
    copy on `n_tile == 0`; adjacent `n_tile = 0/1` CTAs share L2 `q_nope` tiles.
  - Host guards: non-negative 8-aligned strides, 16 B pointers, same-device, output-row
    overlap guards (`H == 1, M > 1`), overflow-free `ranges_disjoint_hy41` checks, M == 0
    handled after validation.
- `overlay/vllm/models/hy_v4_flash/nvidia/sm121_ops.py`:
  - `try_mla_uk_cat_w8a8_bf16` / `try_mla_uv_w8a8_bf16` prefer the new SMEM ops when live
    (0 B scratch, single pass); legacy `scratch_u8` kernels remain as fallback.
  - `_SPARSE_EXTEND_WIN_M` default `8448 -> 384`; `_ENABLE_SPARSE_MLA_BMM_W8A8` default `1`;
    `run_sparse_sp_full_heads_bf16` evaluates `use_sparse_bmm_w8a8` once on `m_half` and
    forces `min_rows = 1` for O1/O2 and tail windows.

### W18.4-P2 — 42L register-direct PTPC FP8 `mrope_norm` + 12L Indexer slab merge + SWA FP8 halo

- `fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41` (`csrc` + Python wrapper
  `_fused_mrope_norm_kv_ptpc_hy41`): schema takes split `kv_lora_in [M, 512]` and
  `k_pe_in [M, 64]`, optional `q_bf16_out` / `kv_bf16_out` / `kv_ptpc_fp8_out` /
  `kv_ptpc_scale_out`, required `qc_fp8_out` / `qc_scale_out` / `kv_cache_fp8_out`,
  `eps_q`, `eps_kv`, `rotary_dim` (64), `pow2_scale`. Writes BF16-rounded normalized
  values to both BF16 optional output and per-token FP8 scale/pack; all-finite masking
  avoids NaN/Inf suppression.
- `run_swa_sp_full_heads_bf16`: calls the PTPC kernel with `q_bf16_out = None` and
  `kv_bf16_out = None`; packs SWA halo as `512 B/row` FP8 + 16 B-aligned `4 B/row` scale
  (`-49.6%` wire), rank 1 combines `[halo ; my]` and feeds `cutlass_scaled_mm` directly;
  odd `rows % 16 != 0` tails use a padded scratch view.
- `run_sparse_sp_full_heads_bf16`: Step 1 runs one slab-merged W8A8 GEMM
  `[q_c_raw | kv_lora | gate_32h | tk_raw]` (reusing `ihc_boundary_h3072_hc4_fp8_bf16`
  prequant) and `idx_key_half = token_key_norm(tk_raw)`; long-seq (`seq > 2048`) merges
  `q_b_proj + indexer.query_projection` in one W8A8 GEMM; short-seq keeps the 8,192-row
  `_hy41_sp_qb_w_col` view (0 extra FLOPs).
- `compact_hy41_prefill_weights`: adds 256-MiB slab tags `sp_qkv_gate_tk`
  (`[qkv_a; gate_full; tk_proj]`, 9,920 / 10,432 rows, 256 B-aligned offsets) and
  `sp_qb_idxq` (`[q_b; query_proj]`, 10,240 / 11,264 rows), binds TP shards, keeps
  `_hy41_sp_qkv_gate_w_col` and `_hy41_sp_qb_w_col` compatibility views, and exposes
  `*_tk_*` / `*_idxq_*` column-major views + concatenated scales.
- `maybe_quantize_indexer_onload_fp8`: added post-conversion `_hy41_w_row` / `_hy41_ws_row`
  / `_hy41_w_col` validation inside the atomic rollback try block.
- Load-hook order unchanged: `maybe_quantize_target_lm_head_fp8` ->
  `maybe_quantize_indexer_onload_fp8` -> `prepare_hy41_sp_prefill_replicas` ->
  `compact_hy41_prefill_weights`.

### W18.4-P3 — Fused Dual-Transport RS finish -> LatentUp W8A8

- New kernels: `roce_add_sys_fp8_quant_bf16_hy41_kernel` (DirectMesh, `192` threads,
  `grid = M_half`, `ld.global.cv` peer read, `(local + peer) * eff_routed_scale` -> PTPC FP8)
  and `roce_split_rs_finish_fp8_quant_hy41_kernel` (OneShot, persistent rows over
  `launch.grid_x` so the RoCE tail counter grid stays ABI-consistent). Both use
  `sm_warp_amax[6]` / `sm_warp_finite[6]` (48 B SMEM, `__launch_bounds__(192, 4)`).
- Python: `sp_reducescatter_plain_finish_fp8_bf16` dispatches both transports; 
  `run_moe_sp_local_latent_bf16` computes `eff_routed_scale` before finish and calls
  `_run_rowwise_w8a8_gemm_bf16(lat_q, lat_s, up_w_col, up_ws_row, residual=shared_half)`
  (fused `beta=1` residual). Falls back to `sp_reducescatter_plain_finish_bf16` when the
  fused path is unavailable.
- `SPARK_HY41_LATENT_UP_W8A8`: `PROFILE=reference` default `0`, `PROFILE=fast` default `1`
  (`scripts/tp2.sh`); `SPARK_HY41_MROPE_NORM_PTPC_FP8=1` added to `tp2.sh`,
  `.env.local.example`, `startup_accel._AV_KEY_ENV_VARS`, and Dockerfile Stage-3
  `nm -D` / `torch.ops` symbol gates.

## 3. Verification Status

- CPU/C++20 host simulator `tools/sim_wave18_phase4.cpp` compiled with
  `g++ -std=c++20 -O2 -Wall -Wextra -Werror` and passed (32-bank bijection 0 conflicts,
  `M in {1, 17, 32, 33, 384}` cosine 1.0 vs FP32 reference, NaN/Inf/zero propagation,
  192-thread RS+FP8 bit identity).
- `tools/test_wave18_phase4.py` added for wiring, dispatch mocks, slab layout/rollback,
  and fused RS finish behavior.
- Hardware (GB10 locked-clock microbenchmark/TTFT/KLD and `tools/check_spills.py`) gates
  are left for the next on-device window; implementation was committed with code-only
  validation while the test rig was in use.
