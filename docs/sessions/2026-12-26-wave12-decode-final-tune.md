# Wave 12 Decode Final Tune (`wave12` over `origin/wave11` `e7d1660`)

## 1. Root-Cause Diagnosis of Wave 10/11 `T = 0.9, top_p = 1.0` Decode Bottlenecks

Baseline (`thinking=false, max_tokens=2048, T=0.9, top_p=1.0`):
- `structured C=1`: `140.3 tok/s` (`ITL p50/p95 = 55.0 / 65.0 ms`)
- `structured C=2`: `240.2 tok/s` (`ITL p50/p95 = 63.3 / 82.7 ms`)
- `structured C=4`: `397.4 tok/s` (`ITL p50/p95 = 76.1 / 86.6 ms`)
- `structured C=8`: `640.5 tok/s` (`ITL p50/p95 = 95.0 / 137.1 ms`)
- `code C=1`: `83.2 tok/s` (`ITL p50/p95 = 60.0 / 72.0 ms`)

Five concrete decode bottlenecks accounted for the remaining `>20%` gap to physical LPDDR5X ceiling:
1. **Full-Vocab `120,832` FP32 `lm_head` RoCE AllGather at `T = 0.9, top_p = 1.0`**: `SPARK_HY41_TARGET_LOCAL_GREEDY` only covered `T == 0.0`, forcing every `T = 0.9` step onto a `1.93 - 15.47 MB/step` AllGather (exceeding the `4 MiB` One-Shot CUDA Graph buffer at `C >= 2`) plus multi-launch full-vocab rejection sampling.
2. **`T > 0` `AdaptiveVerification` & `1-Split Y-Tree` Over-Optimism + `C > 1` Eager Spill**: Uncalibrated greedy `confidence_head` survivals over-scheduled doomed tail drafts under `T = 0.9` on `code`/`prose`, while partial 1-request `CopyDrafter(31)` matches at `C = 2..8` pushed `num_tokens > 64` out of FULL CUDA Graph (`137.1 ms` `ITL p95` spike).
3. **`B > 1` `DFly` `out_proj` `Bx` Weight Streaming & Disabled Survival Gate**: `grid(64, batch)` re-read `7.73 MiB` `out_proj` FP8 weights `B` times (`433 MiB/step` at `C = 8`), forcing `_DFLY_FUSED_OUT_PROJ_MAX_B=1` in `7292224`.
4. **`16`-CTA Router Under-Occupancy (`33%` of `48` GB10 SMs)**: `BN = 32` (`16` CTAs) left `32` SMs idle and serialized `BM = 64` inside `16` SMs (`+0.40 ~ +5.63 ms/step` in `7292224`).
5. **Target `lm_head` BF16 Weight DRAM Floor (`371.2 MB/step`)**: Addressed via opt-in Track B `SPARK_HY41_TARGET_LM_HEAD_FP8=1` (`linear_w8a16_ptpc_f32`, `-185.6 MB/step` DRAM, `-185.6 MiB/rank` UMA).

## 2. Four-Commit Architecture (`origin/wave11..wave12`)

1. **Commit 1 (Track A, `KL = 0.000000`)**: `32 B/row` TP-local `T > 0` (`top_p = 1.0`) sharded LSE + Philox Gumbel-Max verification (`SPARK_HY41_TARGET_LOCAL_STOCHASTIC=1`, `60,416 = 59 x 1,024` exact Philox alignment, `97%` second-pass RNG skip) covering `C = 1..8` linear, `CopyDrafter(31)`, and `C = 1` `1-Split Y-Tree`, plus `ΔREG=0` `int32_t` PTPC stride hardening.
2. **Commit 2 (Track A, `0-ULP` at `T=0`)**: `SPARK_HY41_AV_TEMP_BETA=0.15` & `SPARK_HY41_YTREE_TEMP_BETA=0.12` temperature-aware survival calibration (`C = 1` `YTREE_STEP_STATE` invariant strictly preserved) + `SPARK_HY41_AV_RESPECT_CUDAGRAPH_CAP=1` (`C > 1` `<= 64` FULL CUDA Graph hard cap on non-all-copy steps).
3. **Commit 3 (Track A, `0-ULP`, `STACK=0, LOCAL=0`)**: `1x`-weight `8`-lane sub-warp commutative butterfly `dfly_out_proj_add_top2_ptpc_bf16` (`B = 1..64`), `step >= 3` DFly survival gate (`cum_surv < min(0.75 * AV_MIN_SURVIVAL, 0.06)`), and full-`48`-SM `64`-CTA (`BM = 16, BN = 8`, `4`-way per-M-tile parallel Top-16) `router_gemm_topk16_512_bf16`.
4. **Commit 4 (Opt-In Track B, `SPARK_HY41_TARGET_LM_HEAD_FP8=0` default)**: Direct-FP32 Tensor-Core epilogue `linear_w8a16_ptpc_f32` (`53/53` ops) + post-DFly-share chunked FP8 quantization & zero-hole slab packing of target `language_model.lm_head`.
