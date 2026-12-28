# 2026-12-26 — Wave 9b Prefill Overhaul (`wave9b` over `wave8` `e8910f5`)

## Summary

Implemented the 4-commit Wave 9b structural prefill overhaul on `2x NVIDIA DGX Spark (GB10, sm_121a, TP=2)` targeting `>= 5,200 - 5,650+ tok/s` `16K` cold prefill (`+10 - 15%+` over `spark-ernie55`) while locking `M <= 64` speculative decode (`0%` regression), `0 B` MoE weight duplication (`38.92 GiB/rank`), `STACK=0, LOCAL=0` across all AOT CUDA & TileLang kernels, and untouched `PROFILE=lossless`.

## 4-Commit Breakdown

1. **Commit 1 (`1/4`) — Unified SM121 Cutlass `W8A8` Dense Prefill & Zero-Copy Merged Slab GEMMs**:
   - Unified `_run_rowwise_w8a8_gemm_bf16` onto `torch.ops._C.cutlass_scaled_mm` (`SUBCHUNK_M=4096`) with reusable L2-chunked in-place residual scratch and co-located `[fused_qkv_a_proj ; linear_gate]` and `[routed_expert_down_proj ; shared_experts.gate_up_proj]` inside existing `256-MiB` zero-hole FP8 slabs (`0 B` extra memory).
2. **Commit 2 (`2/4`) — Local `M/2` Latent MoE Projections & `30`-Layer SWA `64h` SP Full-Heads**:
   - Added zero-own-duplication peer shards (`+1.963 GiB/rank` SWA + `+0.270 GiB/rank` `shared_experts` = `+2.233 GiB/rank`, `HY41_NON_KV_RSS_GIB=88.4`, `KV_CACHE_MAX_BYTES=19.00 GiB`).
   - Extended `swa_sink_mha_prefill_bf16` to `64h` + `swa_sink_mha_prefill_bf16_offset` (`q_row_offset`, `kv_row_offset`) with `1,152 B/tok` strided `kv_pack` gather and window-trimmed `kv_b` projections (`0` `[M, 3072]` AG/RS on `30` SWA layers), plus `pack/unpack_moe_sp_latent_route_hy41` (`3,200 B/row`) for local `M/2` `down_proj` / `router` / `up_proj` / `shared_experts` across `41` MoE layers.
3. **Commit 3 (`3/4`) — Phase-Split Prefill Packed-FP4 MoE, `12 MiB` L2 Peer-First Combine & Mid-`W2` DirectMesh RS**:
   - Added `prefill_moe_fp4.py` + `build_moe_window_tiles_hy41`, `nvfp4_quant_bf16_hy41`, `clamped_swiglu_nvfp4_quant_bf16_hy41`, `unswizzle_humming_active_experts_fp4_hy41`, `moe_l2_combine_cast_zero_f32_bf16_hy41`, and `roce_split_rs_{begin,finish_plain}_bf16` (`0` GPU->CPU `.item()` syncs, `0 B` extra MoE weight RAM, `[2048, 1536]` FP32 = `12.0 MiB < 24 MiB` L2 combine, Peer-First mid-`W2` 0-SM RDMA overlap).
4. **Commit 4 (`4/4`) — `12`-Layer Sparse MLA `seq > 2048` `16h` Extend, Parity Suite & Docs**:
   - Switched `sink_mla_extend_bf16_{16h,32h}_kernel` output stores from `__stcs` to L2-retaining 128-bit `uint4` stores for immediate `_v_up_proj` consumption, locked `try_sink_mla_extend_bf16` out of CUDA Graph capture and `M <= 64` decode (`MIN_ROWS=65`), enabled `SPARK_HY41_SM121_MLA_EXTEND=2` in `PROFILE=fast`, and updated `Dockerfile`, `tools/test_sm121_kernels.py`, `docs/kernel-map.md`, and `docs/ideal-ceiling.md`.
