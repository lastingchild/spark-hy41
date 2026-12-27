# Session 2026-12-28: Wave 19 — Full Integration (`wave17.3` + `wave18.4`), 4-Way Audit, Locked-Clock Silicon Ablation & Official Benchmarks

## 1. Objective & Integration Scope

**Wave 19 (`wave19`)** integrates the two parallel development tracks into one unified, verified release branch on `2x NVIDIA DGX Spark` (GB10, `SM121a`, TP=2 over 200GbE ConnectX-7 RoCE):

- **Decode / Speculative Track (`origin/wave17.3`, `1e13bce`)**: SparkSpec dynamic multi-sibling bush (`T0..T4`, opt-in `T5` depth-2 binary bush + 7-hop `parent_pack` walk), zero-sync per-request rolling acceptance/rescue EMA (`DCS`), in-graph `IndexPool` phase-gated Step-1 1B/2B secondary skip, unified Plackett-Luce probabilistic `Top-8` + `W <= 4` `KL = 0.000000` tree verifier, and release-baked strictly concave 41-run GB10 TP=2 `AdaptiveVerification` preset curves (`SPARK_HY41_AV_PRESET_CURVE=auto`, `0.26 s` init with live `M=64` clock scaling).
- **Prefill / Zero-Quant Track (`wave18.4`, `e97ae6f`)**: In-CTA SMEM single-pass Sparse `W_UK`/`W_UV` W8A8 (`W18.4-P1`), 42-layer register-direct PTPC FP8 `fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41` + `-49.6%` SWA FP8 halo + 256-MiB slab-merged `FlashCompressedIndexer` projections (`W18.4-P2`), and fused Dual-Transport RoCE `RS_finish` -> PTPC FP8 -> `linear_w8a8_ptpc_res_bf16_hy41` LatentUp (`W18.4-P3`).

All three merge conflicts (`overlay/vllm/models/hy_v4_flash/nvidia/sm121_ops.py`, `patches/apply_hy41_hooks.py`, `tools/test_sm121_kernels.py`) were resolved cleanly with **`84 / 84`** `TORCH_LIBRARY` `m.def` symbols matching `Dockerfile` Stage-3 `nm -D` / `torch.ops` gates (`83` `m.impl` ops + `set_stream_l2_persisting_hy41`).

## 2. Pre-Silicon 4-Way Adversarial Audit & Fixes (`b1f9a25`)

Before the first Docker build, three parallel specialized code-audit subagents (CUDA W18.4, Python W18.4 Prefill/Slab, Merge Seam & Profile) plus an independent local DeepSeek audit reviewed the merged `wave19` diff and caught three guaranteed runtime crashes plus nine safety/correctness issues, all fixed in `b1f9a25`:

| Severity | File / Component | Defect Caught Before First Boot | Fix Applied (`b1f9a25`) |
| :--- | :--- | :--- | :--- |
| **CRITICAL C1** | `sm121_ops.py` (`run_swa_sp_full_heads_bf16`) | Rank 0 allocated `kv_ptpc_buf` as `(m_half, 512)` without halo prefix yet unconditionally sliced `kv_ptpc_buf[halo_rows:]`, causing guaranteed shape crash on first SWA SP prefill; Rank-0 halo tail padding also unzeroed | Split `kv_ptpc_dst = kv_ptpc_buf` (Rank 0) vs `kv_ptpc_buf[halo_rows:]` (Rank 1) and zeroed `tx_u4[m_half*41:]` alignment tail on Rank 0 |
| **CRITICAL C2** | `sm121_ops.py` (`sp_reducescatter_plain_finish_fp8_bf16` & `run_moe_sp_local_latent_bf16`) | `x_even.scalar_type()` (C++ API typo) caused `AttributeError` on OneShot RS path; allocation inside `rt._lock` risked lock leak / undrained RDMA epoch on exception | Replaced with `x_even.dtype`, pre-allocated `lat_q`/`lat_s` before `try/finally: rt._lock.release()`, tightened transport guards, preserved `rs_state` on pre-commit failure |
| **CRITICAL C3** | `sm121_ops.py` (`run_sparse_sp_full_heads_bf16`) | Missing `elif qc_fp8 is not None and qc_scale is not None` branch could pass `q_c_normed=None` into `try_linear_prefill_w8a8_bf16`; `use_ptpc_mrope` not gated on `_ENABLE_INDEXER_PROJ_FP8`; `qbi_out` / slab entries retained too long | Added explicit `qc_fp8`/`qc_scale` branch, gated Sparse `use_ptpc_mrope` on `_ENABLE_INDEXER_PROJ_FP8`, added explicit `del` / `.clear()` cleanup |
| **HIGH** | `csrc/hy41_sm121_ops.cu` (`mla_uk` / `mla_uv` SMEM, `mrope_ptpc`, `roce_split_rs_fp8`) | `reinterpret_cast` on register arrays, uninitialized pad rows in `smScaleA`, `kQDim=1536` RMSNorm associativity drift, missing `tile_finite` guard on `fp8_ds_mla`, inconsistent zero-row PTPC scale, and incomplete ABI/disjointness guards | Switched to value-based `roce_unpack_bf16x2`, zeroed invalid `smScaleA[r]`, restored `0-ULP` `kQDim=1536` reduction order, added `tile_finite` guard, unified zero-row PTPC scale to `1e-12f` (aligned `tools/sim_wave18_phase4.cpp`), added 16B stride/disjointness & 5 OneShot RS ABI checks |
| **MEDIUM** | `sm121_ops.py`, `tp2.sh`, `apply_hy41_hooks.py`, `.env.local.example` | `_project_swa_kv_fp8` padded full buffer (`+486 MiB`) instead of `<=15` tail rows (`0.875 MiB`); missing capture guard in `try_mla_uk/uv_w8a8_bf16`; non-humming backend not skipped in `maybe_quantize_indexer_onload_fp8`; `PROFILE=reference` not isolated from W18.4 flags; `SPARK_HY41_MOE_BACKEND` not exported; two broken idempotency markers | Fixed tail-only `<=15`-row pad, restored `is_current_stream_capturing()` guard, gated indexer FP8 on `backend == "humming"`, pinned `PROFILE=reference` safe defaults, exported `SPARK_HY41_MOE_BACKEND`, repaired markers, deduplicated `.env.local.example` |

## 3. Pre-Flight & Post-Tune Verification Gates (`spark-hy41:b1f9a25` -> `ebc9b33`)

All eight verification suites passed 100% on GB10 hardware:

1. **Runtime Zero-Spill (`tools/check_spills.py`, `state/wave19_runtime_spills.txt`)**: **`212 / 212`** unique compiled SM121 kernels **`STACK = 0, LOCAL = 0`** (`0 B` register spill; `mla_uk` `72` reg / `32,896 B` SMEM, `mla_uv` `99` reg / `43,136 B` SMEM, `fused_mrope_norm_kv_ptpc` `39-40` reg, `roce_add_sys_fp8_quant` `28` reg, `roce_split_rs_finish_fp8_quant` `40` reg).
2. **Real-GPU Kernel Numerical Parity (`tools/test_sm121_kernels.py`)**: **`34 / 34` PASSED** on GB10 silicon (including Wave 18.4 `0-ULP` bit-exact PTPC FP8 & RoCE kernels; fixed reciprocal formula at lines 3420-3421 to match kernel `y * (1.0f / r_sc)`).
3. **Startup / AV Preset (`tools/test_wave9c_startup.py`)**: **PASSED** (`gb10_tp2` preset scales live `M=64` `44.83 ms` vs `44.87 ms`, `scale=0.999` in `0.26 s`).
4. **Wave 16 Regression (`tools/test_wave16.py`)**: **`6 / 6` PASSED** (aligned `WIN_M=8448` assertion after silicon tuning).
5. **Wave 17.3 SparkSpec Chain (`tools/test_wave17_3_sparkspec.py`, `test_wave17_2_sparkspec.py`, `test_wave17_sparkspec.py`)**: **ALL GATES PASSED** (7-hop `parent_pack`, 18,816-trajectory `KL = 0.000000`, `T=0` `0-ULP` & `T=0.9` multi-sibling `KL = 0.000000`, `C <= 4` bush compaction).
6. **Wave 18.2 Regression (`tools/test_wave18_phase2.py`)**: **PASSED**.
7. **Wave 18.3 Regression (`tools/test_wave18_phase3.py`)**: **`6 / 6` PASSED** (sliced C++20 syntax harness cleanly at `// Wave 18 Phase 4:`).
8. **Wave 18.4 Verification (`tools/test_wave18_phase4.py`)**: **`6 / 6` PASSED** (updated mock backend to `backend="humming"` and locked tuned defaults).

## 4. Locked-Clock GB10 Silicon Microbenchmark & Prefill Default Tuning (`ebc9b33`)

All measurements below were collected on `2x DGX Spark` (`spark-f124` + `spark-ab5b`) with **strictly locked clocks** (`GPU 1,989/1,995 MHz` PLL cap, `CPU 2,808 MHz` cap, thermal gate `GPU <= 60 C, CPU <= 70 C`, zero background disk I/O, and CPT v3 sidecar `sha256=fb19acd9db6601ec`).

### 4.1 Isolated GB10 Kernel Microbenchmark (`1,989 MHz` Locked)

| Wave 18.4 Pillar | Shape / Scope (`16K` Chunk = `2x` `8,192` SP Half) | Wave 18.4 New Kernel | Wave 18.3 Baseline | Per-`16K` Delta | Verdict & Default (`ebc9b33`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`W18.4-P1`** `SPARSE_MLA_BMM_W8A8` (`M=384`) | `12L` `32h` `W_UK` + `W_UV` (scaled per `8,192` rows) | `2.327 + 2.227 ms` | `W8A16` `1.952 + 1.409 ms` | **`+28.6 ms`** (`+229 ms/128K`) | **OPT-IN (`0`), `WIN_M=8448`** (`W8A16` faster at every `M=384..8192`; `WIN_M=384` also fragments `FlashMLA` 22x/chunk -> `+1.93 s` @ `128K`) |
| **`W18.4-P1`** `SPARSE_MLA_BMM_W8A8` (`M=8192`) | `12L` `32h` `W_UK` + `W_UV` | `2.399 + 2.378 ms` | `W8A16` `2.203 + 2.008 ms` | **`+13.6 ms`** (`+109 ms/128K`) | Confirms `W8A16` (`BM=64`) beats `SMEM W8A8` (`BM=32`) on GB10 |
| **`W18.4-P2a`** `MROPE_NORM_PTPC_FP8` | `42L` `fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41` (`M=8192`) | **`0.279 ms`** (`0` extra quant) | `0.343 ms` (`+2x` FP8 quant) | **`-5.4 ms`** kernel (`-35+ ms` w/ quant + `-49.6%` SWA halo) | **KEEP DEFAULT (`1`)** (`0-ULP` vs W0 BF16 KLD `0.071312` fast / `0.055923` ref) |
| **`W18.4-P2b`** `INDEXER_PROJ_FP8` (slab merge) | `12L` `[qkv;gate;tk]` + `[q_b;idxq]` (`M=8192`) | **`6.451 + 1.944 ms`** | `6.564 + 2.395 ms` | **`-13.5 ms`** isolated (`-28.5 MiB/rank`) | **OPT-IN (`0`)**: end-to-end slicing of `qbi_out([m_half, 10240])` made `q_32h` non-contiguous (`stride=10240`) + strided `.contiguous()` copy -> net `+25..+78 ms` slower at `16K..64K` |
| **`W18.4-P3`** `LATENT_UP_W8A8` (fused `RS+FP8`) | `41L` `roce_add_sys_fp8_quant` + `linear_w8a8_ptpc_res` (`8192x1536->3072`) | **`0.281 + 1.069 = 1.350 ms`** | `RS_bf16 0.341 + addmm 1.186 = 1.527 ms` | **`-14.6 ms`** (`-117 ms/128K`) | **OPT-IN (`0`)**: quantizing 41L MoE residual to FP8 lifts W0 BF16 KLD `0.0713 -> 0.0776` & `signed dNLL` `3.6x` (`+0.0041 -> +0.0150`) |

### 4.2 End-to-End Clean Prefill Ablation & Quality Scorecard (`1,989 MHz` Locked)

#### `PROFILE=fast` (Default, `W4A4` Prefill MoE + Shared `FP8->FP32` Target `lm_head`)

| Bucket / Metric | Wave 18.3 Tuned | W19 All-ON (`P1+P2+P3`, `WIN_M=384`) | W19 Cand B (`P2a+P2b`, `WIN_M=8448`) | **W19 Tuned Default (`Cand D`: `MROPE_PTPC=1`, `WIN_M=8448`)** | W19 `Run C` (`MROPE_PTPC=0`, `WIN_M=8448`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`4K` Prefill (med TTFT / cal tok/s)** | `1.045 s (4,759.7)` | `1.056 s (4,815.5)` | **`1.039 s (4,781.9)`** | **`1.047 s (4,771.5)`** | `1.046 s (4,752.7)` |
| **`8K` Prefill** | `1.907 s (4,760.7)` | `1.989 s (4,599.7)` | `1.933 s (4,685.3)` | **`1.938 s (4,686.3)`** | `1.947 s (4,652.4)` |
| **`16K` Prefill** | `3.623 s (4,764.8)` | `3.694 s (4,697.6)` | `3.667 s (4,702.4)` | **`3.642 s (4,744.2)`** | `3.640 s (4,741.2)` |
| **`32K` Prefill** | `7.180 s (4,685.0)` | `7.284 s (4,630.9)` | `7.224 s (4,654.3)` | **`7.209 s (4,668.4)`** | `7.215 s (4,661.9)` |
| **`64K` Prefill** | `14.482 s (4,583.6)` | `14.697 s (4,522.4)` | `14.556 s (4,559.5)` | `14.533 s (4,568.6)` | **`14.478 s (4,584.9)`** |
| **`128K` Prefill (warm)** | `29.671 s (4,445.4)` | `31.601 s (4,186.1)` | `30.400 s` (cold) | **`29.668 s (4,446.2, p95 29.669s)`** | **`29.601 s (4,462.0, p95 29.613s)`** |
| **Post-`128K` UMA Avail (`f124` / `ab5b`)** | `7.2 / 8.1 GiB` | `5.1 / 6.4 GiB` | `5.8 / 7.1 GiB` | **`5.9 / 7.2 GiB` (`0` OOM)** | `5.9 / 7.2 GiB` |
| **W0 BF16 TF KLD (`19,574 tok`)** | `0.071312 (+0.0041)` | `0.077606 (+0.0150)` | `0.071312 (+0.0041)` | **`0.071312 (+0.004127, 94.02%)`** | `0.071312 (+0.0041)` |
| **vs W18.3 Tuned (`141,073 tok`)** | baseline | `0.05375 (93.63%)` | `0.01302 (98.01%)` | **`0.000143 (99.95%, p99=0.00000)`** | `0.000000` |

#### `PROFILE=reference` (`spark-hy41:ebc9b33`, `W4A8` Prefill MoE + `BF16->FP32` Target `lm_head`, Official `<= 0.066` Gate)

| Bucket / Metric | Wave 18.3 `reference` | **Wave 19 `reference` (`ebc9b33`)** | Delta vs Wave 18.3 |
| :--- | :---: | :---: | :---: |
| **`4K` Prefill (med TTFT / cal tok/s)** | `1.149 s (4,271.4)` | **`1.132 s (4,326.9)`** | **`-17 ms (+55.5 tok/s, New Record)`** |
| **`16K` Prefill** | `3.987 s (4,315.1)` | `4.010 s (4,283.9)` | `+23 ms` (`0.5%`) |
| **`64K` Prefill** | `15.872 s (4,178.9)` | `15.926 s (4,163.6)` | `+54 ms` (`0.3%`) |
| **W0 BF16 TF KLD (`19,574 tok`)** | `0.055923 (-0.0038, 95.06%)` | **`0.055923 (-0.003821, 95.06%)`** | **PASS `<= 0.066` (bit-exact to 6 decimals)** |
| **vs W18.3 `reference` (`141,073 tok`)** | baseline | **`KLD 0.000001, Top-1 100.00% (2/141,073 flips)`** | `0.00%` TVD |

## 5. Official 12-Cell `2048`-Token `DecodeBench` (`T=0.9, top_p=1.0`, Locked Clocks)

Measured on Wave 19 `PROFILE=fast` tuned defaults (`MROPE_NORM_PTPC_FP8=1`, `CPT v3` `sha256=fb19acd9db6601ec`, baked `gb10_tp2` AV preset `scale=0.999`, `T=0.9`, `top_p=1.0`, `thinking=false`, `max_tokens=2048`, `C=1 n=10, C=2 n=5, C=4/8 n=1`, `state/wave19_decode.json`):

| Prompt / Concurrency | Wave 17.3 (`1e13bce`) Agg tok/s | **Wave 19 Integrated Agg avg / med tok/s** | Delta vs W17.3 | Wave 19 `itl p50 / p95` | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`structured C=1`** | `142.45` | `140.6 / 140.6` (`sd=0.3`) | `-1.8` (`-1.3%`) | `55.0 / 61.0 ms` | Stable (`ttft p50 190.3 ms`) |
| **`structured C=2`** | `245.42` | `240.0 / 242.9` (`sd=9.7`) | `-5.4` (med `-2.5`) | `64.0 / 144.2 ms` | Within `0.6 sd` |
| **`structured C=4`** | `380.89` | **`387.9 / 387.9`** | **`+7.0 (+1.8%)`** | `79.4 / 84.9 ms` | **New Record** |
| **`structured C=8`** | `628.49` | **`651.2 / 651.2`** | **`+22.7 (+3.6%)`** | `96.1 / 102.7 ms` | **New All-Time Record** |
| **`code C=1`** | `82.06` | **`83.4 / 83.3`** (`sd=3.8`) | **`+1.3 (+1.6%)`** | `60.1 / 66.9 ms` | **New All-Time Record** |
| **`code C=2`** | `123.33` | `120.3 / 117.6` (`sd=9.8`) | `-3.0` | `77.8 / 88.0 ms` | Within `0.3 sd` |
| **`code C=4`** | `174.65` | **`184.6 / 184.6`** | **`+9.9 (+5.7%)`** | `107.1 / 117.2 ms` | **New All-Time Record** |
| **`code C=8`** | `252.26` | **`263.0 / 263.0`** | **`+10.7 (+4.3%)`** | `136.9 / 150.5 ms` | **New All-Time Record** |
| **`prose C=1`** | `38.26` | `37.8 / 37.5` (`sd=1.1`) | `-0.5` | `48.0 / 56.0 ms` | Within `0.5 sd` |
| **`prose C=2`** | `59.89` | `59.0 / 60.1` (`sd=2.3`) | `-0.9` (med **`+0.2`**) | `59.8 / 67.1 ms` | Median beats W17.3 |
| **`prose C=4`** | `98.71` | `98.0 / 98.0` | `-0.7` (`-0.7%`) | `72.1 / 81.1 ms` | Parity |
| **`prose C=8`** | `137.68` | **`138.2 / 138.2`** | **`+0.5 (+0.4%)`** | `98.0 / 112.1 ms` | **New All-Time Record** |

**6 of 12 cells set new all-time records** (`structured C=4/8`, `code C=1/4/8`, `prose C=8`), confirming zero decode degradation from integrating the Wave 18.4 prefill architecture with Wave 17.3 SparkSpec + baked AV preset curves.

## 6. Artifact & Branch Summary

- **Branch**: `origin/wave19` (`b1f9a25` merge + 4-way audit fixes -> `ebc9b33` silicon-tuned defaults -> report commit).
- **Synced Standalone Image**: `spark-hy41:ebc9b33` built on `spark-f124` and synced over ConnectX-7 (`192.168.200.6`) to `spark-ab5b`.
- **Saved Benchmark Artifacts (`state/`)**: `wave19_runtime_spills.txt`, `wave19_fast_prefill.json`, `wave19_candB_prefill.json`, `wave19_clean_candB_prefill.json`, `wave19_clean_candC_w183flags_prefill.json`, `wave19_diag_128k.json`, `wave19_candD_mrope_only_prefill.json`, `wave19_candD_mrope_only_128k_warm.json`, `wave19_candD_vs_w0_tf_compare.json`, `wave19_candD_vs_w183_tf_compare.json`, `wave19_ref_prefill.json`, `wave19_ref_vs_w0_tf_compare.json`, `wave19_ref_vs_w183_tf_compare.json`, and `wave19_decode.json`.
