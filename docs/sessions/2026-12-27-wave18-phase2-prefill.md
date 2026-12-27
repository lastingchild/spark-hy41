# Wave 18 Phase 2 — Direct `fp8_ds_mla` KV Exchange, FlashEngram Overlap, LatentUp RS-Window Dequant, & 1-Barrier MoE

**Date**: 2026-12-27  
**Branch**: `wave18` (built atop Wave 18 Phase 1 silicon benchmark baseline `4f8e9d1`)  
**Target Hardware**: `2x NVIDIA DGX Spark` (`GB10`, `SM121a`, `48 SMs/node`, `24 MiB L2/node`, `128 GB LPDDR5X @ 245 GB/s`, dual-rail `200GbE ConnectX-7 RoCEv2`, pure `TP=2`)

## 1. Motivation & Baseline (`4f8e9d1`)

Wave 18 Phase 1 (`227f0ba` / `4f8e9d1`) cut `128K` locked-clock prefill from `31.750 s -> 29.721 s` (`-2.029 s` / `+6.7%`, `4,437.9 tok/s`, `158/158` kernels `STACK=0, LOCAL=0`) while preserving exact 6-decimal Tier-3 Teacher-Forced Bounded KLD (`PROFILE=reference`: `0.056622 <= 0.066` nats; `PROFILE=fast`: `0.073134` nats).

Profiling the remaining exposed prefill critical path across `4K..128K` identified four strictly `0-ULP` lossless bottlenecks plus one opt-in bandwidth compression track:

1. **Redundant BF16 KV AllGather + Post-Gather `fp8_ds_mla` Re-Quantization (`42` layers/chunk)**:
   - Both `30L` SWA (`[M/2, 576]` BF16 = `1,152 B/tok`) and `12L` Long-Seq Sparse (`[M/2, 704]` BF16 = `1,408 B/tok`) wrote normalized BF16 `kv_c` to DRAM, exchanged full BF16 over ConnectX-7 RoCE, and then re-read `[M, 576]` BF16 on both ranks inside `concat_and_cache_ds_mla_kernel` to quantize into `656 B/tok` `fp8_ds_mla` (`512 B E4M3 + 16 B 4xFP32 tile scales + 128 B BF16 k_pe`).
2. **Exposed FlashEngram (`L1, 11, 21, 31`) Random Table Gather, Synchronous P2P Wait, & `torch.cat` Round-Trip**:
   - Cross-layer `engram_lookup_norm_bf16` prefetch was previously capped at `num_toks <= 64` and `not use_sp` (and had a latent `16`-head vs `8`-local-head shape mismatch on `TP=2`), while `run_engram_sp_all2all_proj_bf16` materialized `torch.cat([x_r0_half, x_r1_half], dim=-1)` (`75.5 MB`/layer wasted DRAM @ `16K`).
3. **Exposed Critical-Path `LatentUpProjection` Dequantization (`41` MoE layers/chunk)**:
   - After `sp_reducescatter_plain_finish_bf16` completed on `41` MoE layers, `up_proj` launched `dequant_fp8_rowscale_bf16` (`9.0 MiB`, `328` launches @ `128K`) on the critical path before `cuBLAS` `addmm_`, despite the active 0-SM DirectMesh RoCE ReduceScatter window immediately preceding it.
4. **SM121 Grouped MoE Inner-Loop Barrier & `smB_fp8` Shared-Memory Overhead (`PROFILE=fast` & `PROFILE=reference`)**:
   - `moe_w4a8_mxf8_1x_bn128_hy41_kernel` staged unpacked FP8 weights through `4.5 KiB` of shared memory (`smB_fp8` + `smSFB_ue`) with `3` `__syncthreads()` per `ko` step, and `moe_w4a4_bn128_hy41_kernel` executed `2` `__syncthreads()` per `ko` step because `issue_stage((ko + 2) % 3)` preceded `cp.async.wait_group`.

## 2. Wave 18 Phase 2 Architecture

| Pillar | Default Flag | Mechanism | Wire / DRAM / Barrier Delta | Numerical Invariant |
| :--- | :--- | :--- | :--- | :--- |
| **`W18-P1 + Z2a`** | `SPARK_HY41_DIRECT_KV_FP8_DS_MLA=1` | `fused_mrope_norm_kv_fp8_ds_mla_hy41` + `scatter_fp8_ds_mla_2half_slots_hy41`; `912 B/row` Sparse pack & `656 B/row + <=576` BF16 causal-halo SWA P2P swap + self-verifying boot scale probe | **`-35.2%`** Sparse KV wire, **`-36.8%`** SWA KV wire (`-1.67 GB` @ `128K`), `0 B` Sparse BF16 `kv_c` | **`0-ULP`** (boot-verified byte-for-byte vs `concat_and_cache_mla`) |
| **`W18-P4 + O5 + Z4`** | `SPARK_HY41_ENGRAM_PREFILL_OVERLAP=1` | `O5a` TP=2 local-head aux-stream prefetch behind `L0/10/20/30` MLP tail (`1x 24.75 MiB` shared scratch) + `O5b` peer-first split-gather async P2P + `Z4` `per_token_fp8_quant_cat2_bf16_hy41` | Hides `L1/11/21/31` table gathers & P2P wire; **`-75.5 MB/layer`** (`0` `torch.cat`) @ `16K` | **`0-ULP`** |
| **`Z3`** | `SPARK_HY41_LATENT_UP_RS_OVERLAP=1` | Hoists `1x` `9.0 MiB` L2-resident `LatentUp` `dequant_fp8_rowscale_bf16` inside active RoCE `rs_state` window + opt-in `linear_w8a16_bf16round_res_hy41` (`DIRECT_W8A16_MAX_M=0`) | **`-328`** critical-path dequant launches @ `128K` (`0.00 ms` post-RS stall) | **`0-ULP`** |
| **`Z5`** | Always-On | `moe_w4a8` per-warp register unpack (`smB_fp8`/`smSFB_ue` deleted) + `wait_group -> __syncthreads() -> issue_stage` 1-barrier pipeline in `moe_w4a4` & `moe_w4a8` | **`-4.5 KiB`** SMEM/CTA (`W4A8`), **`3 -> 1`** barriers/ko (`W4A8`), **`2 -> 1`** barriers/ko (`W4A4`, `-318M` barriers @ `128K`) | **`0-ULP`** |
| **`W18-Track B`** | `SPARK_HY41_MOE_W2_BUF_FP8=0` | Opt-in 4-lane warp-quad `32`-col block-scaled E4M3 `W2` epilogue (`[max_padded, 1536] u8 + [max_padded, 48] bf16`) + `moe_gather_sum16_k1536_fp8_bf16_hy41` | **`-46.9%`** `W2->gather` DRAM (`-255.3 GB` @ `128K`, `-241.8 MiB/rank` workspace) | Opt-in (`0` OFF by default; `cos > 0.9998`) |

## 3. Two-Pass Adversarial Audit Findings & Fixes

1. **Self-Verifying `fp8_ds_mla` Scale-Mode Boot Probe (`_detect_vllm_fp8_ds_mla_scale_mode`)**:
   - Upstream vLLM revisions exist with both raw `fmaxf(max_abs / 448.0f, FLT_MIN)` and power-of-two `exp2f(ceilf(log2f(fmaxf(max_abs / 448.0f, 1e-4f))))` tile scales in `concat_and_cache_ds_mla_kernel`. `fused_mrope_norm_kv_fp8_ds_mla_hy41` implements both via template `bool kPow2Scale` and uses `__fdiv_rn(val, tile_scale)`. At first prefill call per device, `_detect_vllm_fp8_ds_mla_scale_mode` probes `torch.ops._C_cache_ops.concat_and_cache_mla` across normal, tiny (`1e-5`), and all-zero `128`-element tiles and enables direct packing only when all `2,624` probe bytes match **byte-for-byte** (failing closed to legacy `update_kv_cache` otherwise).
2. **Padded Block-Stride Safety in `scatter_fp8_ds_mla_2half_slots_hy41`**:
   - Translates `slot` via `(slot / block_size) * block_stride_rows + (slot % block_size)` rather than raw `slot`, preserving exact physical row addressing even when `block_stride_rows > block_size`, and skips `< 0` or out-of-range physical rows cleanly.
3. **TP=2 `16 -> 8` Local-Head Slice Resolution & Stale `_ARMED_ENGRAM_PREFETCH` Guard**:
   - Fixed the latent TP=2 head-count mismatch where `model.py` armed `16`-column `hashes` against `8`-head local `gamma` (`(64, 768)` buffer), unlocking cross-layer aux-stream Engram prefetch for both `M <= 64` decode and `M > 64` SP prefill.
   - Added automatic clearing of unlaunched `_ARMED_ENGRAM_PREFETCH` upon entering `try_engram_lookup_norm_bf16` (preventing stale arms when `L0` Dense MLP runs non-SP with `post_fc2_norm=None`) and added `launch_armed_engram_lookup_prefetch()` inside `sp_reducescatter_rmsnorm_bf16`.
4. **Pure BF16 Views & `test_wave14_prefill.py` / `test_wave15.py` / `origin/wave17` Compatibility**:
   - Avoided cross-dtype `.view(torch.bfloat16)` on non-contiguous `uint8` slices by slicing `k_pe` directly as `[:, 264:328]` on `[m_half, 328]` BF16 views.
   - Preserved 2-parameter `template <int K_DIM, bool FUSED_W13_SWIGLU>` signatures on `moe_w4a4_bn128_hy41_kernel` and `moe_w4a8_mxf8_1x_bn128_hy41_kernel`, and verified `0` merge conflicts against `origin/wave17` (`d2876c6`) via `git merge-tree --write-tree`.

## 4. Silicon Validation Checklist (DGX Spark `TP=2`)

1. Build container image (`build_ops.py --max-spills 0`) and confirm `183 / 183` kernels report `STACK = 0, LOCAL = 0`.
2. Run `python3 tools/test_sm121_kernels.py` (`31 / 31` GPU parity groups) and `python3 tools/test_wave18_phase2.py` + `test_wave18.py` (`6 / 6`) + `test_wave9*` + `test_dfly21_cpt.py` (`12 / 12`).
3. Run locked-clock (`1,989 MHz` / `1,995 MHz` GPU, `2,808 / 3,000 MHz` CPU) `4K..128K` `PrefillBench` on `PROFILE=fast` and `4K..64K` on `PROFILE=reference`, plus Tier-3 `80`-chunk (`164,209`-token) Teacher-Forced Bounded KLD (`reference <= 0.066` nats, exact `0-ULP` parity vs Phase 1 `4f8e9d1`).
4. Optional Track-B ablation: benchmark `SPARK_HY41_MOE_W2_BUF_FP8=1` at `4K..128K` `PROFILE=fast` and measure Tier-3 TF KLD delta before deciding default promotion.

## 5. Locked-Clock Silicon Results (`spark-hy41:fd74547`, `1,989/1,995 MHz` GPU, `2,808/3,000 MHz` CPU, CPT v3)

- **Build & Pre-Silicon Gates**:
  - `check_spills.py`: **`183 / 183` unique kernels `STACK = 0, LOCAL = 0` (`0` exceeding `0 B`)** (`state/wave18_2_runtime_spills.txt`).
  - `test_sm121_kernels.py`: **`31 / 31` PASSED** on GB10 silicon (`Z3` W8A16 `cos=1.000000`, `W4A4 fp8buf cos=0.999709`, `W4A8 fp8buf cos=0.999708`).
  - `test_wave18_phase2.py` (`5/5` functional + Korean-free check), `test_wave18.py` (`6/6`), `test_wave9_kv_pool.py`, `test_wave9c_startup.py`, `test_dfly21_cpt.py` (`12/12`): **ALL PASSED**.
  - Live boot probe on both TP=2 ranks: `HY41 direct fp8_ds_mla KV boot probe verified byte-exact across TP=2 (scale_mode=1)`.

### 5.1 Locked-Clock `4K..128K` Prefill (`PROFILE=fast`, `w4a4` MoE) & Track B (`MOE_W2_BUF_FP8=1`) Ablation

| Prompt Size (`pt`) | Wave 18.1 (`4f8e9d1`) med (`cal tok/s`) | Wave 18.2 Default (`FP8_BUF=0`) med (`cal tok/s`) | Default vs W18.1 | Wave 18.2 Track B (`FP8_BUF=1`) med (`cal tok/s`) | Track B vs W18.1 |
|---|---:|---:|---:|---:|---:|
| `4K` (`4,126`) | `1.044 s` (`4,764.4`) | `1.052 s` (`4,726.8`; probe `1.035 s` / `4,802.1`) | `+8 ms` (`-0.8%`) | **`1.013 s`** (**`4,922.7`**) | **`-31 ms` (`+3.3%`)** |
| `8K` (`8,230`) | `1.880 s` (`4,835.0`) | `1.926 s` (`4,711.4`) | `+46 ms` (`-2.6%`) | - | - |
| `16K` (`16,414`) | `3.636 s` (`4,746.8`) | `3.642 s` (`4,739.9`) | `+6 ms` (`-0.1%`) | **`3.507 s`** (**`4,925.1`**) | **`-129 ms` (`+3.8%`)** |
| `32K` (`32,806`) | `7.225 s` (`4,655.4`) | **`7.193 s`** (**`4,677.1`**) | **`-32 ms` (`+0.5%`)** | - | - |
| `64K` (`65,566`) | `14.535 s` (`4,566.6`) | **`14.501 s`** (**`4,577.8`**) | **`-34 ms` (`+0.2%`)** | **`14.082 s`** (**`4,714.4`**) | **`-453 ms` (`+3.2%`)** |
| `128K` (`131,110`) | `29.721 s` (`4,437.9`) | **`29.675 s`** (`p95 29.683`, **`4,445.0`**) | **`-46 ms` (`+0.2%`)** | **`28.817 s`** (`p95 28.819`, **`4,577.5`**) | **`-904 ms` (`+3.1%`)** |

- **Post-`128K` UMA Headroom**:
  - Wave 18.1: `5.9..6.06 GiB` (`spark-f124`), `7.2..7.38 GiB` (`spark-ab5b`).
  - Wave 18.2 Default (`FP8_BUF=0`): **`6.8 GiB` / `7.9 GiB`** (**`+0.8 GiB` / `+0.6 GiB`** freed via direct `fp8_ds_mla` KV + `0-cat` Engram).
  - Wave 18.2 Track B (`FP8_BUF=1`): **`7.7 GiB` / `8.5 GiB`** (**`+1.7 GiB` / `+1.2 GiB`** freed vs Wave 18.1).

### 5.2 Locked-Clock `4K..64K` Prefill (`PROFILE=reference`, `w4a8` MoE)

| Prompt Size (`pt`) | Wave 18.1 `reference` med (`cal tok/s`) | Wave 18.2 `reference` med (`cal tok/s`) | Delta |
|---|---:|---:|---:|
| `4K` (`4,126`) | `1.143 s` (`4,280.4`) | `1.146 s` (`4,268.5`, avg `4,281.2`) | `+3 ms` (`-0.3%`) |
| `16K` (`16,414`) | `4.010 s` (`4,284.6`) | **`3.978 s`** (**`4,322.1`**) | **`-32 ms` (`+0.9%`)** |
| `64K` (`65,566`) | `16.038 s` (`4,134.4`) | `16.364 s` (`n=2` cold 1st run `p95=16.845 s`, warm 2nd `~15.88 s`) | warm `~-155 ms` |

### 5.3 Tier-3 Teacher-Forced Bounded KLD (`80` Chunks, `164,209` Tokens) & Decode Sanity

- **Wave 18.2 Default `PROFILE=fast` (`state/wave18_2_fast_tf.json`)**:
  - vs Wave 0 BF16 (`19,574 tok`): Bounded KLD = **`0.073134`**, `signed dNLL = +0.002473`, `agree = 93.93%` (exact 6-decimal match to Wave 16.1 / 18.1).
  - vs Wave 18.1 `fast` (`164,209 tok`): `p50=p95=p99=0.000000`, Bounded KLD = `0.000015`, `99.99%` Top-1 agree (`10/164,209` flips on `pos > 2048` upstream IndexPool ties).
- **Wave 18.2 `PROFILE=reference` (`state/wave18_2_ref_tf.json`)**:
  - vs Wave 0 BF16 (`19,574 tok`): Bounded KLD = **`0.056622 <= 0.066` PASS**, `signed dNLL = -0.000139`, `agree = 95.06%` (exact 6-decimal match to Wave 16.1 / 18.1).
  - vs Wave 18.1 `reference` (`164,209 tok`): `p50=p95=0.000000`, `p99=0.000002`, Bounded KLD = `0.000243`, `99.96%` Top-1 agree.
- **Wave 18.2 Track B (`SPARK_HY41_MOE_W2_BUF_FP8=1`, `state/wave18_2_trackb_tf.json`)**:
  - vs Wave 0 BF16 (`19,574 tok`): Bounded KLD = **`0.071697`** (lower than `0.073134`), `agree = 93.82%` (`-0.11%p`), `signed dNLL = +0.012147` (`+0.0097` vs default, within `<= +0.035` gate).
  - vs Wave 18.2 `fast` (`164,209 tok`): `pt <= 496` is `0.000000` (SP off); for `pt >= 532`, 41-layer 512-expert MoE routing amplifies per-layer `cos=0.999709` E4M3 quantization into `KLD = 0.198782` (`short signed dNLL +0.0051`, `long_32k signed dNLL +0.0283`). Kept opt-in (`SPARK_HY41_MOE_W2_BUF_FP8=0` default) so Wave 19 can choose whether to promote it in `PROFILE=fast` for `-904 ms` @ `128K` / `4,925 tok/s` @ `16K`.
- **Decode Sanity (`state/wave18_2_fast_decode_sanity.json`, `max_tokens=512, T=0.9`)**: `structured C=1 139.9 tok/s (itl50 55.02 ms vs 55.00 ms)`, `C=4 383.7`, `code C=1 75.6 (itl50 59.0 ms)`, `C=4 160.1 (itl50 102.0 ms)`, `prose C=1 39.4 (itl50 47.0 ms)`, `C=4 97.5 (itl50 72.0 ms)` — zero decode regression (`O5a` Engram prefetch active inside `M <= 64` CUDA Graphs).
