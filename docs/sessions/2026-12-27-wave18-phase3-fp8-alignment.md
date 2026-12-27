# Session 2026-12-27: Wave 18 Phase 3 — Official `INT4 + fp8 option ON` (`PROFILE=reference`) Precision Alignment & Over-Budget BF16 Elimination

## 1. Objective & Precision Standard (`PROFILE=reference`)

Built strictly on top of **`origin/wave18.2` (`fd74547`)** (preserving all 15 pre-silicon audit fixes untouched), **Wave 18 Phase 3 (`wave18.3`)** aligns `spark-hy41`'s prefill and Sparse MLA execution paths with the exact precision standard of **`PROFILE=reference`**:

- **`PROFILE=reference` Target Definition**: Tencent's official HuggingFace **`tencent/Hy4.1-flash-INT4`** specification with vLLM's **`fp8` option enabled** (`fp8_per_channel` Dense/MLA/Engram/`DFly2.1` + per-row `FP8` `63.5B` Engram N-gram tables + `fp8_ds_mla` `656 B/tok` KV cache, Tier-3 `19,574`-token Teacher-Forced `Bounded KLD <= 0.066` nats, `KL = 0.000000` speculative decoding, and `BF16 -> FP32` target `lm_head` pinned).
- **`PROFILE=fast` (Default)**: Shares the exact same `fp8_per_channel` + `Engram FP8` + `fp8_ds_mla` + `KL = 0.000000` foundation while running `M >= 129` prefill Routed MoE on `391.1 TFLOP/s` `W4A4` NVFP4 Tensor Cores and sharing the validated `FP8 -> FP32` target `lm_head`.

## 2. Layer-by-Layer Audit Findings & Phase 3 Remediations

A full module-by-module audit of `origin/wave18.2` (`fd74547`) against `INT4 + fp8 option ON` surfaced three remaining over-budget `BF16` compute/memory bottlenecks where weights were already stored in `FP8` (or unquantized inside `FlashCompressedIndexer`) yet executed on half-rate `97.7 TFLOP/s` `BF16` Tensor Cores instead of `195.5 TFLOP/s` `FP8` Tensor Cores:

| ID | Subsystem | Over-Budget `BF16` Path in `wave18.2` (`fd74547`) | Wave 18 Phase 3 `FP8` Remediation | Compute / Memory Impact |
| :--- | :--- | :--- | :--- | :--- |
| **`W18.3-P1`** | `41x` `LatentUp` (`[1536 -> 3072]`) + `41x` `shared_experts.down1` + `L0.down1` residual GEMMs | `cutlass_scaled_mm` lacked a `beta=1` `BF16` residual epilogue (`tmp + add_` cost `+26.4 ms` @ `16K`), forcing `LatentUp` onto `9.0 MiB` `FP8 -> BF16` dequant + `97.7 TFLOP/s` `cuBLAS addmm_` (`3.18 TFLOPs`/rank @ `16K`, `25.4 TFLOPs`/rank @ `128K`) and forcing `42x` `down1` GEMMs to allocate temporary `BF16` scratch + `656` `.add_` launches @ `16K` | **`linear_w8a8_ptpc_res_bf16_hy41`**: Zero-spill SM121 `BM=64, BN=128, BK=64` 3-stage 1-barrier `m16n8k32` `E4M3 x E4M3 -> FP32` (`UE8M0 = 0x7F`) Tensor-Core kernel with bank-conflict-free `q ^ ((r >> 1) & 3)` SMEM swizzle, 1D tile-major grid (`0` `gridDim.y` ceiling), and fused `beta=1` in-place `BF16` residual + optional bias epilogue (`SPARK_HY41_LATENT_UP_W8A8=1`, `SPARK_HY41_W8A8_FUSED_RESIDUAL=1`) | **`2x` Tensor-Core ceiling (`195.5` vs `97.7 TFLOP/s`)** on `41x` `LatentUp`, **`0` `9.0 MiB` BF16 dequants**, **`0 B` temp residual buffer**, and **`-656` `.add_` launches** per `16K` chunk |
| **`W18.3-P2`** | `12x` Long-Seq (`seq > 2048`) Sparse MLA `32h` `W_UK` (`[32, 512, 192]`) & `W_UV` (`[32, 256, 512]`) | Executed via `mla_uk_cat_w8a16_bf16` / `mla_uv_w8a16_bf16` (`FP8 -> BF16` register/SMEM unpack + `97.7 TFLOP/s` `BF16` Tensor Cores; `1.45 TFLOPs`/rank @ `16K`, `11.6 TFLOPs`/rank @ `128K`) | **`mla_uk_cat_w8a8_bf16_hy41`** & **`mla_uv_w8a8_bf16_hy41`** (`SPARK_HY41_SPARSE_MLA_BMM_W8A8=1`, `MIN_M=65`): Fused `q_pe` `[192:256] -> out[512:576]` copy + per-`(m, h)` dynamic `E4M3` quantizer + `BM=64, BN=128, BK=64` `m16n8k32` `W8A8` BMM; aliases dead `mqa_w` (`196 B <= 1,024 B`) during `W_UK` and dead `q_cat_w` (`516 B <= 1,152 B`) during `W_UV` (`M <= 64` decode stays `W8A16`) | **`2x` Tensor-Core ceiling (`195.5` vs `97.7 TFLOP/s`)** across all `12` long-seq Sparse MLA layers at **`0 B` extra UMA allocation** |
| **`W18.3-P3`** | `12x` Sparse `FlashCompressedIndexer` projections | `query_projection` (`[2048/3072, 1024/1536]`) and `token_key_projection` (`[128, 3072]`) remained unquantized `BF16` (`~57-81 MiB/rank`, `97.7 TFLOP/s` prefill & `2x` decode weight bytes) because wildcard `--quantization-config` did not target `.indexer.` | **`maybe_quantize_indexer_onload_fp8`** (`SPARK_HY41_INDEXER_PROJ_FP8=1`): Converts only `query_projection` and `token_key_projection` (`24` `LinearBase` modules, `N % 64 == 0, K % 64 == 0`) via `Fp8PtpcOnlineLinearMethod` inside `set_current_vllm_config` prior to `256-MiB` zero-hole slab compaction (`W8A8` prefill / `W8A16` decode), keeping sensitivity-critical `head_weight_projection` (`[16/24, 3072]`) and `key_projection` (`[128, 128]`) pinned in `BF16` | **`-28.5 ~ -40.5 MiB/rank` static UMA freed** (packed into `256-MiB` zero-hole slabs), `2x` prefill Tensor-Core ceiling, and `-50%` decode weight DRAM reads |

## 3. Clean Ablation Matrix & `fd74547` Preservation

Every Phase 2 (`0-ULP`) and Phase 3 (`INT4 + fp8 option ON` `W8A8`) optimization is independently toggleable at container launch via `scripts/tp2.sh` without rebuilding the image:

- `SPARK_HY41_LATENT_UP_W8A8=1` (set `0` to revert `LatentUp` to Phase 2 `Z3` RS-window `BF16` dequant + `cuBLAS addmm_`).
- `SPARK_HY41_W8A8_FUSED_RESIDUAL=1` (set `0` to revert residual `W8A8` GEMMs to `cutlass_scaled_mm` + `tmp` `.add_`).
- `SPARK_HY41_SPARSE_MLA_BMM_W8A8=1` / `SPARK_HY41_SPARSE_MLA_BMM_W8A8_MIN_M=65` (set `0` to revert long-seq Sparse `W_UK`/`W_UV` to `W8A16`).
- `SPARK_HY41_INDEXER_PROJ_FP8=1` (set `0` to keep `FlashCompressedIndexer` `query_projection` & `token_key_projection` in `BF16`).
- `SPARK_HY41_MOE_W2_BUF_FP8=0` (opt-in `1` activates Phase 2 Track-B `32`-col block-scaled `FP8` `W2 -> gather_sum16` buffer, `-46.88%` / `-255.3 GB` DRAM @ `128K`).

## 4. 3-Round Adversarial Bug-Hunt Fixes (`Test 6`)

- **Round 1 (`csrc/hy41_sm121_ops.cu` — Dispatcher, Register Spills & IEEE-754 `NaN` Semantics)**:
  - **`R1-1` (`TORCH_LIBRARY` `opcheck` Alias Schema)**: Changed `linear_w8a8_ptpc_res_bf16_hy41` `residual` to `Tensor? residual` (`None` when `out(a!)` is updated in-place) and unified `mla_uk_cat_w8a8_bf16_hy41` / `mla_uv_w8a8_bf16_hy41` scratches into a single 16B-aligned `Tensor(a!) scratch_u8` (`0` `StorageImpl` alias violations, `0` PyTorch `alias::a` warnings).
  - **`R1-2` (`#pragma unroll 1` Zero-Spill Parity)**: Standardized `mla_uk_w8a8_bm64_bn128_hy41_kernel` `ko` loop to `#pragma unroll 1` matching `linear_w8a8_ptpc_res` and `mla_uv_w8a8` under `__launch_bounds__(256, 2)` (`STACK = 0, LOCAL = 0`).
  - **`R1-3` (`fmaxf(NaN, 0.0f) == 0.0f` Suppression Fix)**: Added `all_finite8_f32_hy41` + `__all_sync(0xffffffffu, lane_finite)` / `smWarpFinite` across `mla_q_nope_fp8_cat_pe_hy41_kernel` and `mla_uv_act_fp8_quant_k512_hy41_kernel` so any `NaN`/`Inf` in a row sets `scale = 1.0f` instead of saturating finite neighbors by `1e12`.
- **Round 2 (`sm121_ops.py` — UMA Scratch Footprint, `O1`/`O2` Precision Invariance & Rollback)**:
  - **`R2-1` (`<= 512`-Row L2 Windowing on Non-Aliased `scratch_u8=None`)**: Windowed non-SP / `DFly2.1` `16,896`-token calls in `512`-row chunks, capping `_MLA_W8A8_SCRATCH_CACHE` at `<= 4.13 MiB/rank` (`16h`) / `<= 8.25 MiB/rank` (`32h`) instead of leaking `133.0 ~ 266.1 MiB/rank` permanently.
  - **`R2-2` (`O1`/`O2` Subrange `0-ULP` Uniform `W8A8` & Rank Consensus)**: Gated `use_sparse_bmm_w8a8` symmetrically on `m_half >= _SPARSE_MLA_BMM_W8A8_MIN_M` and routed all `w_rows >= 1` subwindows of that prefill pass through `W8A8` (`min_rows=1`), preventing `<65`-row `O1`/`O2` remainder slices from mixing `W8A16` inside a `W8A8` prompt.
  - **`R2-3` (Exception Rollback & Predicate Parity)**: Added attribute rollback on exception in `maybe_quantize_indexer_onload_fp8`, exact 1-to-1 `can_latent_up_w8a8` shape/alignment checks, fused `o_bias` in SWA split-`o_proj`, and safe 3D non-contiguous `residual` fallback handling.
- **Round 3 (Boundary, Singleton-Head Stride, Same-Device & Byte-Range Disjointness)**:
  - **`R3-1` (`H == 1, M > 1` Overlapping-Row Race & Non-Negative Stride Guards)**: Enforced unconditional non-negative strides (`stride >= 0` even at `M == 1` / `H == 1`) and `out.stride(0) >= max(256, H * out.stride(1))` in both C++ and Python for `mla_uv_w8a8_bf16_hy41`.
  - **`R3-2` (Same-Device `TORCH_CHECK` & Full Input-vs-Output Byte-Interval Disjointness)**: Verified all tensors reside on the same CUDA device and all writable ranges (`out`, `scratch_u8`) are strictly disjoint from read-only activations, weights, scales, and bias using overflow-free `size_t` arithmetic.

All 15 pre-silicon audit fixes from `origin/wave18.2` (`fd74547`) are preserved verbatim, zero `wave17.2` speculative-decoding files were touched, and `git merge-tree --write-tree HEAD origin/wave17` exits `0`.
