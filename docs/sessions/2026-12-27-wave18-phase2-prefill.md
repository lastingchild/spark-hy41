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

1. Build container image (`build_ops.py --max-spills 0`) and confirm `164 / 164` kernels report `STACK = 0, LOCAL = 0`.
2. Run `python3 /opt/spark-hy41/tools/test_sm121_kernels.py` (`31 / 31` GPU parity groups) and `python3 tools/test_wave18_phase2.py` (`6 / 6` groups).
3. Run locked-clock (`1,989 MHz` / `1,995 MHz`) `4K..128K` `PrefillBench` on `PROFILE=fast` and `PROFILE=reference`, plus Tier-3 `19,574`-token Teacher-Forced Bounded KLD (`reference <= 0.066` nats, exact `0-ULP` parity vs Phase 1 `4f8e9d1`).
4. Optional Track-B ablation: benchmark `SPARK_HY41_MOE_W2_BUF_FP8=1` at `16K..128K` `PROFILE=fast` and measure Tier-3 TF KLD delta before deciding default promotion.
