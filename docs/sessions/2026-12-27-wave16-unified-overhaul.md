# Wave 16 Unified Prefill (`P1+P2+P3`, `0-ULP`) & `C=2,4,8` Decode (`P5`, `KL=0.000000`) Overhaul

**Date**: 2026-12-27  
**Baseline**: `origin/wave15` (`cbf04c27f62a53d4df160420fbccfd62ef24d744`)  
**Target Branch**: `wave16`  
**Target Platform**: 2x NVIDIA DGX Spark (`GB10`, `SM121a` / ARM64, 48 SMs, 24 MiB L2/node, 128 GB unified LPDDR5X @ 245 GB/s practical stream ceiling, dual-rail 200GbE ConnectX-7 RoCEv2, `TP=2` pure)

## 1. Wave 15 Live Silicon Interim Baseline (`1,989 MHz` GPU / `3,000 MHz` CPU Locked, `PROFILE=fast`)

Locked-clock prefill benchmarking on `origin/wave15` (`cbf04c2`) confirmed **`+8.2% ~ +11.0%` further TTFT speedup over Wave 14** across every context tier (`-13.36 s` vs Wave 13 at `128K`):

| Context Tier (`prompt_tokens`) | Wave 14 TTFT (median) | Wave 15 TTFT (median / p95) | Speedup vs Wave 14 | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `4K` first-request cold (`4,189`) | `1.323 s` | **`1.093 s`** | **`-17.4%` (`-230 ms`)** | `ctx=4096` post-KV warmup hits long-seq `sink_mla_extend_bf16` |
| `4K` steady (`4,126`) | `1.148 s` | **`1.050 s`** (`1.065 s`) | **`+9.3%`** | `SPARK_HY41_SPARSE_SP_IDX_SWAP_MIN_SEQ=6144` removes 4K P2P swap |
| `8K` (`8,230`) | `2.117 s` | **`1.947 s`** (`1.982 s`) | **`+8.7%`** | `1D` Tile-Major `12x`-L2 MoE + `50%/50%` Sparse `32h` balance |
| `16K` (`16,414`) | `4.155 s` | **`3.759 s`** (`4.565 s`) | **`+10.5%`** | 2-half `cp.async` MLA extend + `83L` async SP AllGather overlap |
| `32K` (`32,806`) | `8.057 s` | **`7.410 s`** (`7.412 s`) | **`+8.7%`** | Sub-`2 ms` median-to-p95 variance |
| `128K` (`131,110`) | `35.474 s` | **`~32.05 s`** | **`+10.7%` (`-3.42 s`)** | **`4,124 tok/s`** calibrated (`45.408 s -> 35.474 s -> ~32.05 s`) |

## 2. Wave 16 Four-Pillar Architecture (`P1 + P2 + P3 + P5`)

### Pillar 1 (`P1` — `0-ULP` Prefill): `12`-Layer Sparse `32h` L2-Windowed `256`-Row Pipeline + In-Kernel Block-Table Translation
- **Root Bottleneck on Wave 15**: Across `12` Sparse MLA `32h` layers (`run_sparse_sp_full_heads_bf16`), `q_cat_32h` (`[M/2, 32, 576]` = `288.0 MiB` @ `16K`) and `mqa_out_32h` (`[M/2, 32, 512]` = `256.0 MiB` @ `16K`) blew out GB10's `24 MiB` L2 cache by `22.7x`, forcing `13.7 GB` (`16K`) to `109.5 GB` (`128K`) of intermediate LPDDR5X round-trips plus `12` separate `triton_convert_req_index_to_global_index` launches and `[M/2, 2048]` `topk_phys_my` (`67.2 MB/layer`) allocations.
- **Implementation (`csrc/hy41_sm121_ops.cu`, `sm121_ops.py`)**:
  1. Added `translate_logical_kv_row_hy41` and templated `sink_mla_extend_bf16_{32h,16h}_kernel_impl<bool kLogical>` + `sink_mla_extend_logical_bf16` (`SPARK_HY41_SPARSE_LOGICAL_EXTEND=1`), translating logical `IndexPool` Top-`2048` indices via `req_ids` and `block_table` directly inside warp-0 slot staging (`0 B` extra SMEM, `STACK=0, LOCAL=0`) and addressing `kv_u8_rows` (`[num_kv_rows, 656]`) directly by physical row index.
  2. Windowed `[try_mla_uk_cat_w8a16_bf16(..., out=q_cat_w) -> sink_mla_extend_logical_bf16 -> try_mla_uv_w8a16_bf16]` in `WIN_M = 256`-row L2 slices (`SPARK_HY41_SPARSE_EXTEND_WIN_M=256`, `< 64`-row tail coalesced to `<= 319` rows), bounding `q_cat_buf + mqa_buf` to **`17.0 - 21.2 MiB <= 24 MiB` L2** (`-528 MiB/rank` peak intermediate RAM, `-14.5 GB` DRAM @ `16K`, `-116 GB` DRAM @ `128K`, `0-ULP` bit-identical).

### Pillar 2 (`P2` — `0-ULP` Prefill): Fused `84x` `iHC + FP8`, `84x` Strided `SwiGLU + FP8` & `1,024`-Row L2-Subchunked MoE Tail
- **P2a — Fused `ihc_boundary_h3072_hc4_fp8_bf16` (`SPARK_HY41_SM121_IHC_FP8_FUSED=1`)**:
  - Extended `ihc_boundary_h3072_hc4_bf16_kernel<bool kEmitFp8>` to compute dynamic per-token FP8 (`out_fp8`, `scale_out`) in registers strictly from BF16-rounded `out2[0..3]` via `__nv_cvt_float2_to_fp8x2(..., __NV_SATFINITE, __NV_E4M3)` (`0 B` extra SMEM, `0-ULP` bit-identical to `per_token_fp8_quant_bf16`).
  - On `30` SWA attention boundaries and `Layer 0` Dense MLP boundary—where downstream SP execution consumes `(xq, xs)` via `consume_ihc_fp8_prequant` and never reads BF16 `hidden_states`—passes `hidden_out = None` (`need_bf16=False`), eliminating `31` redundant `[M/2, 3072]` BF16 DRAM writes as well (`-84` launches, `-8.8 GB` DRAM @ `16K`).
- **P2b — Fused `clamped_swiglu_fp8_quant_bf16` (`SPARK_HY41_SM121_SWIGLU_FP8_FUSED=1`)**:
  - Register-resident specializations for `I in {768, 1536, 4608, 9216}` (`96/192/576/288` threads) + generic fallback, rounding `silu(g) * u` to BF16 before row `amax` and `fp8x2` packing (`0-ULP`).
  - Dispatches `<kClamped=false>` (`limit <= 0.0`) for `Layer 0` Dense MLP (`I = 9216`) and `41` MoE `shared_experts` (`I = 768`, `SiluAndMul`) and `<kClamped=true>` (`limit = 10.0`) for `ClampedSiluAndMul`, while accepting strided `own_gup_view = dg_out[:, 1536:]` (`gu_stride0 = 3072`) directly—eliminating all `41` `dg_out[:, 1536:].contiguous()` D2D copies (`-125` launches, `-5.16 GB` DRAM @ `16K`).
- **P2c — `1,024`-Row L2-Subchunked MoE 3-GEMM + `combine_output_norm` Tail (`SPARK_HY41_MOE_L2_SUBCHUNK_TAIL=1`)**:
  - Overlaps `shared_half = act0_q @ W_down0` behind `0-SM` DirectMesh RDMA `rs_state`, quantizes `routed_lat_half` once, and executes `1,024`-row L2-resident `[tmp1 = act1_q[s:e] @ W_down1 -> tmp2 = lat_q[s:e] @ W_up -> add_rmsnorm_h3072_bf16(shared_half[s:e], tmp1, tmp2, nw, eps)]` preserving exact left-to-right `bf16(bf16(g0 + g1) + g2) -> RMSNorm` order (`-451` launches, `-16.53 GB` DRAM @ `16K`, `0-ULP`).

### Pillar 3 (`P3` — `0-ULP` Prefill & UMA Peak Cut): `84/84` (`100%`) Full SP + SWA `64h` Incremental `1,024`-Row Sliding `kv_b`
- **P3a — `Layer 0` Dense MLP `M/2` Sequence Parallelism (`SPARK_HY41_DENSE_MLP_SP=1`)**:
  - Replicates `Layer 0` Dense MLP peer `gate_up_proj` (`[18432, 3072]` FP8) and `down_proj` (`[3072, 9216]` FP8) shards (`+81.0 MiB/rank`, excluding MoE `shared_experts` via `shared_expert_ids`), eliminating the very last `[M, 3072]` AllGather + ReduceScatter pair in the 42-layer model (**`84 / 84` (`100%`) Full SP**, `-192.4 MiB` RoCE wire @ `16K`, `-302 MiB` peak buffer).
- **P3b — `30`-Layer SWA `64h` Incremental `1,024`-Row Sliding `kv_b` Buffer (`SPARK_HY41_SWA_SP_KV_WIN_M=1024`)**:
  - Replaces the full-rank `[8736, 64, 448]` (`478.6 MiB`) `q_kv_flat` allocation in `run_swa_sp_full_heads_bf16` with a reusable `[1728, 28672]` (`94.5 MiB`) sliding ring (`-384.1 MiB/rank` peak RAM).
  - Shifts only the `<= 576`-row `win=512` causal overlap across `1,024`-row steps (`< 128` tail coalesced), projecting **every `kv_b` row once** (`0` extra FLOPs, `0` extra `14.0 MiB` `w_mha_col` reads) and keeping `swa_sink_mha_prefill_bf16_32h_kernel` untouched.

### Pillar 5 (`P5` — `KL = 0.000000` `C = 2, 4, 8` Decode): SM121 Tensor-Core `dfly_out_proj_add_top2` (`B = 2..64`) + `1 <= C <= 4` Multi-Request `1-Split Y-Tree`
- **P5a — SM121 `m16n8k16` Tensor-Core `dfly_out_proj_add_top2_tc_ptpc_k128_bf16_kernel` (`SPARK_HY41_DFLY_FUSED_OUT_PROJ_MAX_B=64`)**:
  - At `C = 2, 4, 8` (`B = 2..64`), Wave 15 fell back (`MAX_B=1`) across all `7` `DFly2.1` draft steps to `2`-launch `[out_proj -> local_delta [B, 60416] BF16 DRAM write/read -> dfly_local_add_top2_bf16]`.
  - Added a `256`-thread (`8`-warp, `BM = 16, BN = 64, K = 128`, `20.0 KiB` SMEM, `2` CTAs/SM) `mma.sync.aligned.m16n8k16` kernel that pre-stages swizzled `[16, 128]` BF16 `low` into `smA[2][16][8]`, streams `7.73 MiB` FP8 `w_fp8` **once per `16`-request tile** (`1.0x` across `C = 2..16`) via double-buffered `cp.async`, and tracks `8`-register `(grp, grp+8)` Top-2 candidates directly in registers (`0` inner-loop shuffles/SMEM, `0 B` `local_delta` DRAM, `-7` launches/step).
- **P5b — Multi-Request `1 <= C <= 4` `1-Split Dynamic Y-Tree` (`SPARK_HY41_YTREE_MAX_REQS=4`)**:
  - Expanded persistent `YTREE_STEP_STATE` to `int32[64, 8]` (`2 KiB`) with `YTREE_MAX_TOKENS = 32` (`<= 64` FULL CUDA Graph cap), indexing `YTreeState + req * 8` (with `in_yt = (request >= 0) & (request < 4)` masked loads) across `swa.py`, `indexpool_prepare.py`, `indexpool_ops.py` (`tl.static_range(0, 4)` disjoint scan), and `engram_ops.py`.
  - Supports arbitrary mixed `tree + linear` batches (`CopyDrafter` overrides, `(tree_pos & 3) == 3` `IndexPool` boundary blocks, or `s6 >= u_d` linear requests coexist seamlessly in the same batch), `16 B/row` TP-local greedy verify, `32 B/row` TP-local stochastic verify, multi-request `verify_stochastic_ytree`, and 2D `(total_progs, num_yt_reqs)` post-verify KV/tail/hidden/snapshot compaction with explicit `tail_table_stride0`.
  - Updated startup pre-warm from `(8, 16, 32)` to `(8, 32, 64)` in both `patches/apply_hy41_hooks.py` and `startup_accel.py` so `HAS_YTREE=False` (`> 32`) warms prior to `AdaptiveVerification` profiling.

## 3. Multi-Pass Adversarial Code Bug-Hunt Findings & Resolutions

| # | Location | Severity | Defect Found During Adversarial Audit | Fix Applied & Locked in `tools/test_wave16.py` |
| :- | :--- | :--- | :--- | :--- |
| 1 | `sm121_ops.py` (`try_dfly_out_proj_add_top2_ptpc_bf16`) | **Critical** | Host guard checked `cta_scratch.dtype != torch.int32`, whereas `_lc_cta_scratch` and `csrc/hy41_sm121_ops.cu` require `torch.float32` (`at::kFloat`), which would have forced `100%` fallback on `B = 1..64`. | Fixed guard to `cta_scratch.dtype != torch.float32`; verified in `test_p5a_tensor_core_dfly_out_proj_add_top2`. |
| 2 | `sm121_ops.py` (`run_swa_sp_full_heads_bf16`) | **High (`0-ULP`)** | On multi-request prefill batches (`num_reqs > 1`) where `q_start[r] % 64 != 0`, an unaligned `1,024`-row window cut shifts request-local `64`-row query tiles (`q_tile_start`) and `32`-key online-softmax tile boundaries. | Gated sliding `kv_b` on `num_reqs == 1` or `query_start_loc_cpu` availability and snapped multi-request window cuts to exact `qs_r + 64*k` tile boundaries (`0` GPU syncs, `100%` tile identity). |
| 3 | `ytree_hy41.py` (`propose_trees`, `prepare_batch`) | **High (`KL=0`)** | Under optional `SPARK_HY41_DFLY_TOPK_PROB > 0` on a mixed `T=0` + `T>0` batch, `all(temp > 0)` allowed `is_ytree=True`, disabling `has_sp` importance correction for the `T>0` request in `verify_stochastic_tp_local`. | Tightened both checks from `all(...)` to `any(temp > 0)` whenever `prob_draft_active` is enabled. |
| 4 | `csrc/hy41_sm121_ops.cu` (`sink_mla_extend_logical_bf16`) | **High** | Legacy `kv_flat` `[num_pages, 64*656]` indexing (`(sl >> 6) < num_pages`) would truncate valid tail KV rows whenever `total_kv_rows % 64 != 0`. | Addressed `kv_rows` `[num_kv_rows, 656]` directly via `sl * page_stride_bytes` with `sl < num_kv_rows`; tested with `741`-row non-multiple-of-64 pool. |
| 5 | `sm121_ops.py` (`can_swa_sp_full_heads`) & `ytree_hy41.py` (`post_verify_compact`) | **Medium** | `can_swa_sp_full_heads` lacked `is_window_layer` symmetry check (guarding `need_bf16=False`), and `post_verify_compact` early return skipped defensive `step_state[:4].zero_()`. | Added `not getattr(attn_layer, "is_window_layer", False)` guard and unconditional `self.step_state[:YTREE_MAX_REQS].zero_()` on early exit. |
| 6 | `csrc/hy41_sm121_ops.cu` (`pack_bf16_out_u4_to_fp8_u2_hy41`) | **Low (`PTX`)** | Scalar `__nv_cvt_float_to_fp8` x8 emitted `8` scalar conversions instead of `4` vectorized `__nv_cvt_float2_to_fp8x2` instructions used by `per_token_fp8_quant_bf16`. | Unified onto `__nv_cvt_float2_to_fp8x2(..., __NV_SATFINITE, __NV_E4M3)` for `100%` PTX instruction parity. |
