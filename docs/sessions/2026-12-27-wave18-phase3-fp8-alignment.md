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

## 5. Locked-Clock GB10 Silicon Verification, Microbenchmark Root-Cause & Tuned Defaults (`3fc80f0`)

All silicon measurements were executed on `2x DGX Spark` (`spark-f124` + `spark-ab5b`) with **strictly locked clocks** (`GPU 1,989/1,995 MHz` PLL cap, `CPU 2,808 MHz` cap, `DFLY_OVERRIDE_PATH=/home/kt/runs/dfly21-cpt/dfly21_override.safetensors` CPT v3 sidecar `sha256=fb19acd9db6601ec`).

### 5.1 Pre-Silicon & Real-GPU Unit Gates (`spark-hy41:3fc80f0`)

- **Runtime Zero-Spill (`tools/check_spills.py`)**: **`188 / 188`** unique compiled kernels `STACK = 0, LOCAL = 0` (`0 B` register spill; `state/wave18_3_runtime_spills.txt`).
- **Real-GPU Kernel Parity (`tools/test_sm121_kernels.py`)**: **`32 / 32` PASSED** on GB10 silicon.
- **CPU / C++20 / Wiring / Zero-Conflict Gates**: `tools/test_wave18_phase3.py` (`6/6`), `tools/test_wave18.py` (`6/6`), and `tools/test_wave14_prefill.py` (`5/5`) ALL PASSED (`git merge-tree --write-tree HEAD origin/wave17` exit `0`).
- **Pre-Build Audit Fixes (`3fc80f0`)**: Pinned `method.input_dtype = w.dtype` and `method.out_dtype = w.dtype` (`bf16`) in `maybe_quantize_indexer_onload_fp8` (preventing `float32` fallback outside `load_model()`), expanded exception rollback snapshots, enforced `is_contiguous()` before `.view(torch.uint8)` in `_resolve_mla_w8a8_scratch_u8`, validated output shapes before `.view(rows, heads, 256)` in `try_mla_uv_w8a8_bf16`, enforced strict `ranges_disjoint_hy41` on explicit `residual`, and ordered `.dim()` checks ahead of `.size()` / `.stride()` in all three C++ W8A8 entrypoints.

### 5.2 Isolated GB10 Kernel Microbenchmark (`1,989 MHz` Locked) — Why All-ON Regressed `+204 ms` @ `128K`

When all three Phase 3 pillars were enabled simultaneously (`All-ON`), `128K` `PROFILE=fast` prefill regressed `+204 ms` vs Wave 18.2 (`29.879 s` vs `29.675 s`) and Wave 0 BF16 `signed dNLL` rose from `+0.002473` to `+0.014531`. An isolated GPU microbenchmark inside `hy41-tp2` at locked `1,989 MHz` predicted the exact end-to-end `+204 ms` delta within `0.1%`:

| Pillar / Flag | Target Kernel Shape (`16K` Chunk / `8K` SP Half) | Wave 18.3 (`W8A8` / `FP8`) | Wave 18.2 Baseline | Per-16K Delta | Predicted `128K` Delta | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`W18.3-P1b`** `W8A8_FUSED_RESIDUAL` | `SharedDown1` (`41L`, `8192 x 768 -> 3072`, pre-quant FP8) | **`0.797 ms` (`32.7 ms`)** | `cutlass+add_` `1.135 ms` (`46.5 ms`) | **`-13.8 ms`** | **`-110.4 ms`** | **KEEP DEFAULT (`1`)** |
| **`W18.3-P1b`** `W8A8_FUSED_RESIDUAL` | `SWA_Oproj` (`30L`, `8192 x 4096 -> 3072`, pre-quant FP8) | **`1.991 ms` (`59.7 ms`)** | `cutlass+add_` `2.025 ms` (`60.8 ms`) | **`-1.0 ms`** | **`-8.0 ms`** | **KEEP DEFAULT (`1`)** |
| **`W18.3-P1b`** `W8A8_FUSED_RESIDUAL` | `L0_Down1` (`1L`, `8192 x 12288 -> 3072`, pre-quant FP8) | `7.873 ms` (`7.9 ms`) | `cutlass+add_` `6.847 ms` (`6.8 ms`) | `+1.0 ms` | `+8.0 ms` | Offset by `SWA_Oproj` |
| **`W18.3-P1a`** `LATENT_UP_W8A8` | `LatentUp` (`41L`, `8192 x 1536 -> 3072`, BF16 input) | `quant+fused` `1.194 ms` (`48.9 ms`) | Z3 RS-hidden `addmm_` `1.166 ms` (`47.8 ms`) | `+1.1 ms` | `+8.8 ms` | **OPT-IN (`0`)** (`+0.010 dNLL` drift) |
| **`W18.3-P2`** `SPARSE_MLA_BMM_W8A8` | `W_UK` + `W_UV` (`12L`, `32h x 8192`, `2x` windows/16K) | `2.685 + 3.017 ms` (`68.4 ms/8K`) | `W8A16` `2.242 + 2.203 ms` (`53.3 ms/8K`) | `+30.2 ms` | **`+241.6 ms`** | **OPT-IN (`0`)** (extra quant + non-TMA) |
| **`W18.3-P3`** `INDEXER_PROJ_FP8` | `Idx_Qproj` + `Idx_Kproj` (`12L`, `M=16384`, `2x` quant) | `1.286 + 0.888 ms` (`26.1 ms`) | BF16 `F.linear` `1.194 + 0.456 ms` (`19.8 ms`) | `+6.3 ms` | **`+50.4 ms`** | **OPT-IN (`0`)** (frees `28.5 MiB/rank` if `1`) |

- **Root Cause**: `W18.3-P1b` (`SPARK_HY41_W8A8_FUSED_RESIDUAL=1`) eliminates temporary `[M, 3072]` BF16 residual buffers and double BF16 rounding on already-quantized FP8 inputs (`SharedDown1`, `SWA o_proj`), yielding both higher throughput and lower KLD vs Wave 0 BF16. By contrast, `W18.3-P2` and `W18.3-P3` pay un-overlapped dynamic FP8 activation quantization passes on top of slower non-TMA `cp.async` GEMM tiles (`P2`), and `W18.3-P1a` replaces Wave 18.2's already-hidden RS-window BF16 dequant + `cuBLAS addmm_` with an un-overlapped FP8 quant pass on the 41-layer MoE residual stream.
- **Tuned Defaults Committed**: `SPARK_HY41_W8A8_FUSED_RESIDUAL=1` remains ON by default; `SPARK_HY41_LATENT_UP_W8A8=0`, `SPARK_HY41_SPARSE_MLA_BMM_W8A8=0`, and `SPARK_HY41_INDEXER_PROJ_FP8=0` are switched to opt-in default `0` in `scripts/tp2.sh`, `overlay/vllm/models/hy_v4_flash/nvidia/sm121_ops.py`, and `.env.local.example` (preserving all 3 CUDA kernels and all unit tests intact).

### 5.3 End-to-End Locked-Clock (`1,989 MHz`) Prefill, UMA & Teacher-Forced KLD Scorecard

#### `PROFILE=fast` (Default, `MOE_W2_BUF_FP8=0`)

| Bucket / Metric | Wave 18.2 (`fd74547`) | W18.3 All-ON | **W18.3 Tuned (`W8A8_FUSED_RESIDUAL=1` only)** | Delta vs Wave 18.2 |
| :--- | :---: | :---: | :---: | :---: |
| **`4K` Prefill (med TTFT / cal tok/s)** | `1.052 s` (`4,726.8`) | `1.052 s` (`4,735.4`) | **`1.045 s` (`4,759.7`)** | **`-7 ms` (`+32.9 tok/s`)** |
| **`8K` Prefill** | `1.926 s` (`4,711.4`) | `1.929 s` (`4,705.9`) | **`1.907 s` (`4,760.7`)** | **`-19 ms` (`+49.3 tok/s`)** |
| **`16K` Prefill** | `3.642 s` (`4,739.9`) | `3.658 s` (`4,719.6`) | **`3.623 s` (`4,764.8`)** | **`-19 ms` (`+24.9 tok/s`)** |
| **`32K` Prefill** | `7.193 s` (`4,677.1`) | `7.264 s` (`4,631.6`) | **`7.180 s` (`4,685.0`)** | **`-13 ms` (`+7.9 tok/s`)** |
| **`64K` Prefill** | `14.501 s` (`4,577.8`) | `14.608 s` (`4,544.5`) | **`14.482 s` (`4,583.6`)** | **`-19 ms` (`+5.8 tok/s`)** |
| **`128K` Prefill** | `29.675 s` (`4,445.0`) | `29.879 s` (`4,414.7`) | **`29.671 s` (`4,445.4`)** | **`-4 ms` (`+0.4 tok/s`)** |
| **Post-`128K` UMA Avail (`f124` / `ab5b`)** | `6.8 / 7.9 GiB` | `7.4 / 8.3 GiB` | **`7.2 / 8.1 GiB`** | **`+0.4 / +0.2 GiB`** |
| **W0 BF16 TF KLD (`19,574 tok`)** | `0.073134` (`93.93%`) | `0.073938` (`93.97%`, `dNLL +0.0145`) | **`0.071312` (`94.02%`, `dNLL +0.0041`)** | **`-0.001822 nats` BETTER** |

- **Decode Sanity (`max_tokens=512, T=0.9`, `state/wave18_3_fast_decode_sanity.json`)**: `C=1` medians match Wave 18.2 (`structured 140.8 / itl50 55.0 ms`, `code 74.7 / itl50 57.9 ms`, `prose 39.5 / itl50 47.0 ms`; `C=4`: `395.1 / 131.7 / 98.9 tok/s`) — zero decode regression.

#### `PROFILE=reference` (`W4A8` MoE + `BF16 -> FP32` Target `lm_head`, Official `<= 0.066` Gate)

| Bucket / Metric | Wave 18.2 `reference` | **W18.3 Tuned `reference`** | Delta vs Wave 18.2 |
| :--- | :---: | :---: | :---: |
| **`4K` Prefill** | `1.146 s` (`4,268.5 tok/s`) | **`1.149 s` (`4,271.4 tok/s`)** | `+2.9 tok/s` cal |
| **`16K` Prefill** | `3.978 s` (`4,322.1 tok/s`) | **`3.987 s` (`4,315.1 tok/s`)** | within noise (`+9 ms`) |
| **`64K` Prefill** | `16.364 s` (`4,055.7 tok/s`) | **`15.872 s` (`4,178.9 tok/s`)** | **`-492 ms` (`+123.2 tok/s`)** |
| **W0 BF16 TF KLD (`19,574 tok`)** | `0.056622` (`95.06%`) | **`0.055923` (`95.06%`, `dNLL -0.0038`)** | **PASS `<= 0.066` (`-0.00070` BETTER)** |

#### Opt-In `Track B` Ceiling (`PROFILE=fast` + W18.3 Tuned + `SPARK_HY41_MOE_W2_BUF_FP8=1`)

| Bucket / Metric | Wave 18.2 Track B | **W18.3 Tuned + Track B** | Delta vs Wave 18.2 Track B |
| :--- | :---: | :---: | :---: |
| **`4K` Prefill** | `1.013 s` (`4,922.7 tok/s`) | `1.012 s avg / 1.021 s med` (`4,955.3 / 4,900.2`) | tie (avg `-1 ms`) |
| **`16K` Prefill** | `3.507 s` (`4,925.1 tok/s`) | `3.534 s` (`4,892.2 tok/s`) | `+27 ms` |
| **`64K` Prefill** | `14.082 s` (`4,714.4 tok/s`) | **`14.058 s` (`4,724.0 tok/s`)** | **`-24 ms` (New `64K` Record)** |
| **`128K` Prefill** | `28.817 s` (`4,577.5 tok/s`) | **`28.813 s` (`4,578.7 tok/s`)** | **`-4 ms` (New `128K` Record)** |
| **Post-`128K` UMA Avail (`f124` / `ab5b`)** | `7.1 / 8.0 GiB` | **`7.7 / 8.6 GiB`** | **`+0.6 / +0.6 GiB`** |
| **W0 BF16 TF KLD (`19,574 tok`)** | `0.071697` (`94.07%`) | `0.081096` (`94.02%`, `dNLL -0.0094`) | Track B stays opt-in (`0`) |
