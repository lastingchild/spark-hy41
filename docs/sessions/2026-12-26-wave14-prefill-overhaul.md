# 2026-12-26 — Wave 14 Silicon-Verified Prefill Overhaul & CPT v3 Sidecar Verification (`wave14`)

## Summary

Implemented, audited (2-round cross-model bug hunt + silicon pre-gates), and benchmarked all 4 Wave 14 prefill optimizations together with the `DFly2.1` CPT v3 sidecar (`DFLY_OVERRIDE_PATH`, Stock `confidence_head` frozen) on 2x DGX Spark (`spark-f124` + `spark-ab5b`, ConnectX-7 RoCE TP=2) under locked baseline clocks (`GPU 2,000 MHz` = `1,989 MHz` PLL step, `CPU 3,000 MHz` X925 cap):

- **`PROFILE=fast` (`W4A4` Prefill MoE + `FP8 -> FP32` Target `lm_head`)**:
  - `128K` (`131,110` tok) TTFT dropped from `45.408 s` to **`35.474 s`** (**`-9.93 s`**, calibrated **`3,734.1 tok/s`**, **`+28.5%`** over Wave 13 `2,905.6 tok/s`).
  - `64K` (`65,566` tok) TTFT dropped from `21.000 s` to **`16.659 s`** (**`-4.34 s`**, calibrated **`3,981.9 tok/s`**, **`+23.8%`** over Wave 13 `3,216.8 tok/s`).
  - `32K` (`32,806` tok) TTFT dropped from `8.939 s` (p95 `15.396 s`) to **`8.057 s`** (p95 **`8.063 s`**, calibrated **`4,164.3 tok/s`**, **`+10.6%`**).
  - `16K` (`16,414` tok) TTFT dropped from `4.491 s` to **`4.155 s`** (calibrated **`4,127.6 tok/s`**, **`+7.3%`** over Wave 13 `3,846.4 tok/s`).
  - Out-of-the-box first-request `4K` cold TTFT dropped from `2.425 s` to **`1.323 s`** (**`-1.10 s` / `-45.4%`**) via post-KV `M=2560, ctx=2560` warmup (`0.83 s` at startup).
- **`PROFILE=reference` (`W4A8` Prefill MoE + `BF16 -> FP32` Target `lm_head`)**:
  - `128K` (`131,110` tok) TTFT dropped from `54.400 s` to **`36.389 s`** (**`-18.01 s`**, calibrated **`3,622.1 tok/s`**, **`+48.5%`** over Wave 13 `2,439.1 tok/s`).
  - `64K` (`65,566` tok) TTFT dropped from `23.610 s` to **`17.666 s`** (**`-5.94 s`**, calibrated **`3,750.6 tok/s`**, **`+29.9%`** over Wave 13 `2,887.5 tok/s`).
  - `16K` / `32K` calibrated median reached **`3,859.2 tok/s`** (`+9.6%`) / **`3,814.3 tok/s`** (`+9.8%`) with zero cold p95 spikes (`16K` p95 `11.237 s -> 4.448 s`, `32K` p95 `16.751 s -> 8.809 s`).
- **Speculative Decode (`PROFILE=fast` + CPT v3 Sidecar, `T=0.9, top_p=1.0`, `KL = 0.000000`)**:
  - 12-Cell `DecodeBench` (`thinking=false`) geomean reached **`146.19 tok/s` median / `146.31 tok/s` mean** (vs Wave 13 `145.71 / 144.21 tok/s`), with `prose C=1` climbing **`+12.0%`** (`33.75 -> 37.7 tok/s` agg, `37.9 tok/s` per-stream) and `code C=1` climbing **`+3.8%`** (`83.1 -> 86.3 tok/s`).
  - `CopyDrafter(31)` reached **`143.1 tok/s`** (`code_edit_24fn`), **`104.6 tok/s`** (`json_config_patch`), and **`162.4 tok/s`** (`rag_verbatim_quote`, **`+19.1%`** over Wave 13 `136.4 tok/s`).
- **Quality & Hardware Gates**:
  - `PROFILE=reference` `19,574`-tok Teacher-Forced Bounded KLD vs Wave 0 BF16: **`0.058692 nats <= 0.066` PASS** (`top1_agree = 94.98%`).
  - `PROFILE=fast` `167,970`-tok NLL Fidelity Gate: **`overall_dnll = +0.004724 <= 0.035` PASS** (`max_rep_chunk_diff = 0.0`, `non_finite = 0`).
  - SM121 Register-Spill Gate: **`142 / 142` AOT CUDA kernels + all runtime TileLang kernels `SPILL = 0 (STK = 0, LOC = 0)`**.

---

## 1. Wave 14 Optimizations

1. **Universal `SUBCHUNK_M = 1024` Cutlass `W8A8` Subchunking (`0-ULP` Bit-Exact)**:
   - Updated `_run_rowwise_w8a8_gemm_bf16` (`overlay/vllm/models/hy_v4_flash/nvidia/sm121_ops.py`) to subchunk `residual is None` GEMMs directly into `out[s:e]` (`0 B` scratch, `16 B`-aligned row offsets, `0-ULP` bit-exact).
   - Routed `kv_b` `cutlass_scaled_mm` inside `try_swa_sink_mha_prefill_bf16`, `run_swa_sp_full_heads_bf16`, and `run_sparse_sp_full_heads_bf16` through `_run_rowwise_w8a8_gemm_bf16` with default `SPARK_HY41_PREFILL_W8A8_SUBCHUNK_M=1024` to keep activations resident in GB10's `24 MiB` L2.
2. **`12`-Layer Sparse MLA `32h` SP Full-Heads & `50% / 50%` Complementary Quarter-Split `IndexPool` (`SPARK_HY41_SPARSE_SP_FULL_HEADS=1`)**:
   - Enabled by default in both `PROFILE=fast` and `PROFILE=reference`, gathering zero-own-duplication peer FP8 shards for the `12` Sparse layers (`q_b`, `linear_gate` co-located with `qkv_a`, joint-scale `o_proj`, `W_KV_MHA`, `W_UK`, `W_UV`, `sinks`) into `256-MiB` zero-hole slabs (`HY41_NON_KV_RSS_GIB=89.6`).
   - Replaced `12x` `[M, 3072]` `sp_allgather_bf16` + `12x` `[M, 3072]` `sp_reducescatter_rmsnorm_bf16` (`12,288 B/tok`) with a single packed `[m_half, 704]` (`kv_c[512] | k_pe[64] | idx_key[128]`, `1,408 B/tok`, `-88.5%` wire) gather updating `mla_attn.kv_cache` and `IndexPool` `k_cache`/`tail_cache` identically on both ranks.
   - Short sequences (`seq <= 2048`) skip `IndexPool` query scoring (populating `topk_snapshot` analytically in `< 5 us`) and run window-trimmed `32h` `swa_sink_mha_prefill_bf16_offset(win=2048)`.
   - Long sequences (`seq > 2048`) balance causal `IndexPool` scoring exactly `50.0% / 50.0%` (`Rank 0 -> [0 : M/4) U [3M/4 : M)` = `1/32 + 7/32 = 8/32`, `Rank 1 -> [M/4 : 3M/4)` = `3/32 + 5/32 = 8/32`) via `Q1 <-> Q3` (`2,112 B/row`) P2P swap, synchronize `<= num_reqs * 32` compact `topk_snapshot` tail rows on `L25, 29, 33, 37, 41`, and run local `M/2` `32h` `mla_uk_cat -> sink_mla_extend_bf16_32h -> mla_uv` + unified `K=8192` `o_proj` (`0` ReduceScatter).
3. **Coalesced `16 B` `cp.async` `smSFA_all` Preload in `BN=128` `W4A4` & `W4A8` MoE (`0-ULP`, `0 B` Spills)**:
   - Replaced inner-`ko` synchronous global `A_sf` / `A_sfa32` scatter loads in `moe_w4a4_bn128_hy41_kernel` (`REG=101/105, SHM=27648/24576`) and `moe_w4a8_mxf8_1x_bn128_hy41_kernel` (`REG=90/90, SHM=40960/38400`) in `csrc/hy41_sm121_ops.cu` with stage-0 `16 B` `cp.async` tile preloads into shared memory, preserving `2` CTAs/SM (`16` warps/SM) and `STACK = 0, LOCAL = 0`.
4. **Post-KV `M = 2,560` (`ctx = 2,560`) Prefill Warmup (`SPARK_HY41_PREFILL_WARMUP=1`)**:
   - Added idempotent `maybe_warmup_prefill_kernels_hy41` (`M=512, ctx=0` + `M=2560, ctx=2560`) in `startup_accel.py` / `capture_model` ahead of `empty_cache()` and `lock_workspace()`, warming both short-context SWA/MHA and `ctx > 2048` quarter-split Sparse SP kernels in `0.83 s` at engine boot.
5. **`DFly2.1` CPT v3 Non-Destructive Sidecar Integration (`DFLY_OVERRIDE_PATH`)**:
   - Merged `wave13` CPT v3 (`ad3ac23`: serving-aligned Top-1024 Forward KL warm-start trunk/head CPT with frozen Stock `confidence_head` default + `ytree_hy41.py` `q_len >= 2` `k=1` Slot-0 fix) and mounted `/home/kt/runs/dfly21-cpt/dfly21_override.safetensors` (`sha256=fb19acd9db6601ec...`) ahead of PTPC FP8 quantization (`HY41_STARTUP_ACCEL` manifest-tracked).

---

## 2. Two-Round Bug Hunt & Silicon Pre-Gate Fixes

- **Round 1 + Round 2 Cross-Model Audit (`d097fa7`, `17d46a4`)**:
  - `glp.py`: Wrapped rank-0 GLP `.gguf` header/tensor parsing in `try/except` prior to `tp_group.broadcast_object` so rank-0 I/O errors fail cleanly across all TP ranks instead of hanging NCCL/shm collectives.
  - `sm121_ops.py`: Enforced 8-row (`16 B`-aligned) `chunk_rows` granularity in `sp_quarter_swap_bf16` / `sp_gather_packed_bf16` RoCE staging buffers; enforced `m_pad % 4 == 0` guard for quarter-split indexing.
  - `startup_accel.py`: Rounded warmup `eff_ctx` up to a 64-token KV page boundary (`((ctx + 63) // 64) * 64`) and included `DFLY_OVERRIDE_PATH` edge digest in slab cache key verification.
  - `sparse_prob_draft.py` & `ytree_hy41.py`: Switched rejection-sampling / survival-threshold comparators to strict `>` / `<` (preventing IEEE-754 `-inf >= -inf` false acceptances on zero-mass tokens) and masked `draft_tokens < 0` padding slots to `0.0` survival probability.
  - `train_dfly21_tp2.sh`, `train_dfly21_cpt.py`, `build.sh`, `tp2.sh`: Added `wait -n` fail-fast rank monitoring, `EngineArgs` `**kwargs` forward-compatibility detection, base64 POSIX `/bin/sh` remote build streaming, and banner-safe cubin spill counting.
- **Silicon Pre-Gate & Interleaved-KV Startup Fixes (`724efe1`, `071e183`)**:
  - `csrc/hy41_sm121_ops.cu` (`724efe1`): Preserved unconditional `previous_out[row] = win1` across padded/inactive rows in `dfly_combine_top2_pack_kernel` and `dfly_combine_top8_sample_pack_kernel` while emitting `draft_tokens_out = -1LL` on inactive rows, matching `dfly_speculator.py` and `test_dfly_tp_local_top2`.
  - `overlay/vllm/models/hy_v4_flash/nvidia/sm121_ops.py` (`071e183`): Derived `total_strided_pages = int(kv_u8_rows.shape[0]) // 64` directly from `flat_kv_row_view` instead of `(num_blocks * block_stride_rows) // 64`, preventing `setStorage` end-of-storage overshoot on the final physical block of interleaved multi-layer KV pools (`storage_offset > 0`), covered by a new regression test in `tools/test_wave14_prefill.py`.

---

## 3. Silicon Pre-Gates & Zero-Spill Audit (`spark-hy41:071e183`)

All 6 silicon pre-gate suites passed inside `spark-hy41:071e183` prior to serving (`state/wave14_pregate.log` & `state/wave14_runtime_spills.txt`):

| Pre-Gate Suite | Result | Details |
| :--- | :--- | :--- |
| `check_spills.py --max-spills 0` (AOT SM121) | **PASS** | `142 / 142` kernels `SPILL = 0 (STK = 0, LOC = 0)` (`moe_w4a4_bn128` `REG=101/105`, `moe_w4a8_mxf8_1x_bn128` `REG=90/90`) |
| Runtime TileLang / Humming Cubin Audit | **PASS** | `0 B` stack / `0 B` local-memory spills across all compiled runtime cubins |
| `tools/test_sm121_kernels.py` | **PASS** | `27 / 27` SM121 CUDA kernel parity tests passed |
| `tools/test_wave14_prefill.py` | **PASS** | `5 / 5` tests passed (including interleaved `storage_offset=101376` KV view test) |
| `tools/test_wave9_kv_pool.py` & `test_wave9c_startup.py` | **PASS** | Unified KV pool planning & fast-load slab digest tests passed |
| `tools/test_dfly21_cpt.py` | **PASS** | `11 / 11` CPT objective, sidecar hook, and `ytree` `k=1` tests passed |

---

## 4. Locked-Clock (`1,989 MHz` GPU / `3,000 MHz` CPU) Silicon Benchmarks

### 4.1 Startup, Cold TTFT & UMA Footprint

- Post-KV prefill warmup (`M=512, ctx=0` + `M=2560, ctx=2560`): **`0.83 s`**.
- CUDA Graph capture (`M <= 64`): **`9 s`** (`0.03 GiB`).
- Unified KV cache allocation (`15.50 GiB` cap): **`1,810,202` tokens** (`1.73x` `1M` context).
- Out-of-the-box first-request `4K` cold probe (`4,124` tok): **`1.323 s` TTFT** (vs Wave 13 cold `2.425 s`, **`-1.10 s` / `-45.4%`**).
- Post-`128K` `MemAvailable` headroom: **`7.35 GiB` (`spark-f124`) / `7.85 GiB` (`spark-ab5b`)** on `PROFILE=fast`; **`7.28 GiB` / `7.63 GiB`** on `PROFILE=reference` (`SwapUsed = 0`).

### 4.2 `4K..128K` `PrefillBench` — `PROFILE=fast` (`W4A4` MoE, Overhead `178.77 ms`)

| Context (`prompt_tokens`) | Wave 13 TTFT med (p95) | Wave 14 TTFT med (p95) | Wave 13 Cal Med | Wave 14 Raw Med | Wave 14 Cal Med | Delta vs Wave 13 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `4K` (`4,126` tok, first-req cold) | `2.425 s` (`2.425 s`) | **`1.323 s`** (`1.323 s`) | `1,874.5 tok/s` | `3,117.2 tok/s` | **`3,604.2 tok/s`** | **`+92.3%` (`-1.10 s`)** |
| `4K` (`4,126` tok, steady) | `1.124 s` (`2.425 s`) | **`1.148 s`** (`1.164 s`) | `4,360.5 tok/s` | `3,594.1 tok/s` | **`4,257.1 tok/s`** | `-2.4%` (p95 **`-1.26 s`**) |
| `8K` (`8,230` tok) | `2.119 s` (`3.288 s`) | **`2.117 s`** (`2.118 s`) | `4,240.2 tok/s` | `3,886.9 tok/s` | **`4,245.4 tok/s`** | `+0.1%` (p95 **`-1.17 s`**) |
| `16K` (`16,414` tok) | `4.491 s` (`4.504 s`) | **`4.155 s`** (`4.919 s`) | `3,846.4 tok/s` | `3,950.0 tok/s` | **`4,127.6 tok/s`** | **`+7.3%` (`-0.34 s`)** |
| `32K` (`32,806` tok) | `8.939 s` (`15.396 s`) | **`8.057 s`** (`8.063 s`) | `3,764.4 tok/s` | `4,071.9 tok/s` | **`4,164.3 tok/s`** | **`+10.6%` (`-0.88 s`, p95 `-7.33 s`)** |
| `64K` (`65,566` tok) | `21.000 s` (`23.574 s`) | **`16.659 s`** (`17.103 s`) | `3,216.8 tok/s` | `3,939.1 tok/s` | **`3,981.9 tok/s`** | **`+23.8%` (`-4.34 s`)** |
| `128K` (`131,110` tok) | `45.408 s` (`46.907 s`) | **`35.474 s`** (`37.765 s`) | `2,905.6 tok/s` | `3,715.1 tok/s` | **`3,734.1 tok/s`** | **`+28.5%` (`-9.93 s`)** |

### 4.3 `4K..128K` `PrefillBench` — `PROFILE=reference` (`W4A8` MoE + `BF16` `lm_head`, Overhead `184.51 ms`)

| Context (`prompt_tokens`) | Wave 13 Ref TTFT med (p95) | Wave 14 Ref TTFT med (p95) | Wave 13 Ref Cal Med | Wave 14 Ref Raw Med | Wave 14 Ref Cal Med | Delta vs Wave 13 Ref |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `4K` (`4,126` tok) | `1.227 s` (`1.273 s`) | **`1.261 s`** (`1.468 s`) | `3,946.0 tok/s` | `3,272.5 tok/s` | **`3,833.5 tok/s`** | `-2.9%` |
| `8K` (`8,230` tok) | `2.377 s` (`2.382 s`) | **`2.329 s`** (`2.329 s`) | `3,753.4 tok/s` | `3,534.0 tok/s` | **`3,838.1 tok/s`** | **`+2.3%`** |
| `16K` (`16,414` tok) | `4.844 s` (`11.237 s`) | **`4.438 s`** (`4.448 s`) | `3,522.6 tok/s` | `3,698.8 tok/s` | **`3,859.2 tok/s`** | **`+9.6%` (`-0.41 s`, p95 `-6.79 s`)** |
| `32K` (`32,806` tok) | `9.630 s` (`16.751 s`) | **`8.785 s`** (`8.809 s`) | `3,473.1 tok/s` | `3,734.2 tok/s` | **`3,814.3 tok/s`** | **`+9.8%` (`-0.84 s`, p95 `-7.94 s`)** |
| `64K` (`65,566` tok) | `23.610 s` (`27.305 s`) | **`17.666 s`** (`17.671 s`) | `2,887.5 tok/s` | `3,711.4 tok/s` | **`3,750.6 tok/s`** | **`+29.9%` (`-5.94 s`)** |
| `128K` (`131,110` tok) | `54.400 s` (`58.909 s`) | **`36.389 s`** (`36.837 s`) | `2,439.1 tok/s` | `3,603.7 tok/s` | **`3,622.1 tok/s`** | **`+48.5%` (`-18.01 s`)** |

### 4.4 Speculative Decode (`PROFILE=fast` + CPT v3 Sidecar, `T=0.9, top_p=1.0`, `C=4,8 n=1`)

- **12-Cell `DecodeBench` (`thinking=false`, `state/wave14_decode.json`)**:
  - **12-Cell Geomean**: **`146.19 tok/s` median / `146.31 tok/s` mean** (Wave 13: `145.71 / 144.21 tok/s`).
  - `structured` (`C = 1 / 2 / 4 / 8` agg med): **`141.1 / 222.6 / 399.1 / 644.1 tok/s`** (per-stream `C=1`: `142.4 tok/s`, ITL p50 `55.0 / 67.0 / 76.8 / 97.1 ms`).
  - `code` (`C = 1 / 2 / 4 / 8` agg med): **`86.3 / 117.9 / 166.2 / 254.2 tok/s`** (`C=1` **`+3.8%`** vs Wave 13 `83.1 tok/s`, ITL p50 `60.0 / 77.9 / 106.9 / 134.0 ms`).
  - `prose` (`C = 1 / 2 / 4 / 8` agg med): **`37.7 / 59.2 / 91.0 / 135.2 tok/s`** (`C=1` **`+12.0%`** vs Wave 13 `33.75 tok/s`, per-stream `37.9 tok/s`, ITL p50 `47.1 / 59.1 / 73.9 / 103.7 ms`).
- **`DecodeBench` (`thinking=true`, `state/wave14_decode_thinking.json`)**:
  - `structured` (`C = 1 / 4` med): **`75.9 / 174.2 tok/s`**.
  - `code` (`C = 1 / 4` med): **`42.8 / 101.7 tok/s`** (`C=1` mean `44.2 tok/s`).
  - `prose` (`C = 1 / 4` med): **`37.8 / 95.6 tok/s`** (`C=1` mean `37.9 tok/s`).
- **`CopyDrafter(31)` (`state/wave14_copy_decode.json`)**:
  - `code_edit_24fn`: **`143.08 tok/s`** (`accepted = 12.31/step`, `33 / 121` full-31 steps, `accurate = True`, vs Wave 13 `136.84 tok/s`).
  - `json_config_patch`: **`104.61 tok/s`** (`accepted = 5.87/step`, vs Wave 13 `96.50 tok/s`).
  - `rag_verbatim_quote`: **`162.43 tok/s`** (`accepted = 12.25/step`, `27 / 96` full-31 steps, `accurate = True`, **`+19.1%`** vs Wave 13 `136.40 tok/s`).

---

## 5. Quality Gates (Tier-2 & Tier-3)

| Gate | Profile | Metric | Measured | Threshold | Verdict |
| :--- | :--- | :--- | ---: | ---: | :--- |
| Tier-3 `19,574`-tok TF KLD vs Wave 0 BF16 | `PROFILE=reference` (`W4A8`) | Bounded KLD / JSD / TVD / Top-1 | **`0.058692 nats`** (`p50 = 0.000071`) / `0.010457` / `0.046098` / `94.98%` | `<= 0.066` | **PASS** |
| Tier-3 `19,574`-tok TF KLD vs Wave 0 BF16 | `PROFILE=fast` (`W4A4`) | Bounded KLD / JSD / TVD / `signed_mean` dNLL | `0.078183 nats` (`p50 = 0.000119`) / `0.013959` / `0.055558` / `+0.000564` | Diagnostic (`fast`) | Recorded |
| Tier-3 `167,970`-tok NLL Fidelity | `PROFILE=fast` (`W4A4`) | `overall_dnll` / `max_rep_chunk_diff` / `non_finite` | **`+0.004724`** / `0.0` / `0` (`69.14 s`) | `<= 0.035` | **PASS** |
| Tier-2 OpenRouter `80`-Rollout `T=0` | `PROFILE=fast` (`W4A4`) | `exact` / `mean_sim` / `mean_prefix_chars` | `4 / 80` / `0.3433` / `121.5` | Trajectory baseline | Recorded |
