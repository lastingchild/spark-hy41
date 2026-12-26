# 2026-12-26 — Wave 10 Track A: Lossless SM121 Decode Roofline Overhaul (`wave10` over `wave9b` `3c07388`)

## Goal & Constraints
Close the remaining `M <= 64` decode LPDDR5X stall, barrier, launch (`~280` launches/step removed), and unpruned `DFly2.1` `LogitCorrection` bandwidth gaps on `2x DGX Spark GB10 (SM121a, TP=2)` while strictly preserving:
- **`0-ULP` Target Lossless & `M <= 64` Batch Invariance** (`mma.sync.aligned.m16n8k16` preserved across all `M = 1..64` so `tools/verify_c4_m64.py` holds `worst_max_dlp = 0.000000`).
- **`STACK=0, LOCAL=0` (`0 B` spills)** and `<= 36 KiB` static SMEM across all `52` AOT `hy41_sm121` CUDA ops.
- **`100%` FULL CUDA Graph Compatibility** across `CUDAGRAPH_CAPTURE_SIZES = [1..64]` (`0` `.item()` syncs, `100%` rank-synchronized SparkNet `seq` counters).
- **`0%` Prefill Regression & `0 B` Weight Duplication** (`wave9b` `M >= 65/129/512` prefill paths and `PROFILE=lossless` untouched).

*(Near-Lossless Track B — `target.lm_head` `BF12` / `PTPC FP8` — is intentionally deferred until Track A is benchmarked on the cluster.)*

## Sequential 3-Commit Implementation (`wave10`)

1. **Commit 1 (`1/3`) — 4-Stage Register-Unpack `W8A16` PTPC & MLA BMM, Decode Merged Slabs & Gated `o_proj`**:
   - Removed `8 KiB` `smB` SMEM unpack staging from `linear_w8a16_ptpc_*`, `mla_uk_cat_w8a16_*`, and `mla_uv_w8a16_*`, unpacking FP8 E4M3 weights directly in registers via `cvt_fp8x2_to_bf16x2_u32` over bank-conflict-free `w_swz4(wr)` SMEM layout (`3 -> 1` `__syncthreads()` per `K=64` tile across all 5 occupancy tiers: `4`-stage `BM=16xBN=32` `16 KiB`, `BM=16xBN=64` `24 KiB`, `BM=32xBN=32` `24 KiB`, and `3`-stage `BM=64xBN=32` `30 KiB`, `BM=64xBN=64` `36 KiB` SMEM).
   - Added CTA-partitioned single-launch `linear_w8a16_ptpc_pair_bf16` (`[fused_qkv_a_proj ; linear_gate]` & `[routed_expert_down_proj ; shared_experts.gate_up_proj]`, `-83` launches/step, works on both Rank 0 and Rank 1 without contiguous physical adjacency) and `linear_w8a16_ptpc_gated_bf16` (fusing `x * sigmoid(gate)` into `o_proj` `smA` load, `-42` launches/step).
2. **Commit 2 (`2/3`) — Fused `384`-Thread `RoCE+RMSNorm+iHC Boundary`, Single-Launch `router_gemm_topk16_512_bf16` & Engram Lookup RoCE Overlap**:
   - Added `roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16` (`__launch_bounds__(384, 2)`), keeping post-AllReduce Sandwich-RMSNorm BF16 outputs in registers (`uint4 xu`) into `ihc_mlp_boundary`, next-layer `ihc_attn_boundary`, and final `hc_head.fused_post` (`-80` launches/step, `-4.7 MB/tok` DRAM round-trip, `0-ULP`).
   - Added `16`-CTA `router_gemm_topk16_512_bf16` (`BM=16` `4`-stage & `BM=64` `3`-stage + self-resetting last-CTA Top-16 epilogue, `-41` launches/step) and CUDA-Graph fork-join auxiliary-stream `engram_lookup_norm_bf16` prefetch overlapped behind `L0, 10, 20, 30` MLP RoCE wire wait.
3. **Commit 3 (`3/3`) — In-Graph `DFly2.1` Survival-Gated `dfly_out_proj_add_top2_ptpc_bf16`, Dual-RMSNorm Concat & `8 MiB` L2 Persistence**:
   - Added `dfly_lc_dual_rmsnorm_cat_bf16`, `dfly_conf_survival_gate_f32`, `dfly_out_proj_add_top2_ptpc_bf16` (`64` CTAs x `32` `8`-lane sub-warps, `0 B` `[B, 60416]` `local_delta` DRAM traffic, `-34` net launches/step), and `set_stream_l2_persisting_hy41` (`8 MiB` L2 persisting window for `out_proj._hy41_w_row`).
   - Doomed slots `step >= max(2, SPARK_HY41_AV_MIN_DRAFTS)` whose cumulative survival drops below `SPARK_HY41_AV_MIN_SURVIVAL` (`0.08`) early-exit `out_proj` (`7.73 MB/slot`) in-graph while executing the `16 B/req` `pack_buf` RoCE AllGather unconditionally (`0` collective desync risk, `0-ULP` on all verified tokens).
