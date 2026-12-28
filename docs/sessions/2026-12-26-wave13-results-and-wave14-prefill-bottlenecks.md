# Wave 13 Measured Results & Wave 14 Silicon Prefill Bottleneck Analysis (`wave13` `eb6b416`)

All measurements below were recorded on the 2-node DGX Spark `TP=2` cluster (`spark-f124` + `spark-ab5b`, direct ConnectX-7 `200GbE` RoCE) with clocks strictly locked at the production baseline (**`GPU 2,000 MHz` (`1,989 MHz` PLL step) / `CPU 3,000 MHz`**).

---

## 1. Wave 13 Two-Profile Specification & Measured Baseline (`eb6b416`)

### 1.1 Resolved Two-Profile Taxonomy (`fp8_per_channel` Always ON)

- **`PROFILE=reference`** (Official `tencent/Hy4.1-flash-INT4` specification alignment):
  - `fp8_per_channel` ON (`334` Target + `4` `FlashEngram` linears: `W8A16` decode / `W8A8` FP8 Tensor-Core prefill) + `fp8_ds_mla` FP8 KV cache,
  - Full `DFly2.1` on-load PTPC FP8 (`34` dense + `5` `kv_b_proj` + `draft.lm_head`, zero-copy `W8A8` prefill on `M >= 129`),
  - Routed LatentMoE (`41` layers): `W4A16` `HummingIndexedExperts` on decode (`M <= 64`) + zero-duplication Direct-Humming `BN=128` **`W4A8` Prefill MoE (`SPARK_HY41_PREFILL_MOE_MODE=w4a8`)** on `M >= 129`,
  - Target `lm_head` strictly pinned `BF16 -> FP32` (`SPARK_HY41_TARGET_LM_HEAD_FP8=0`),
  - `KL = 0.000000` speculative decoding.
- **`PROFILE=fast` (default)**:
  - Identical `fp8_per_channel` Dense + `fp8_ds_mla` + Full `DFly2.1` on-load PTPC FP8,
  - Routed LatentMoE (`41` layers): `W4A16` decode (`M <= 64`) + zero-duplication Direct-Humming `BN=128` **`W4A4` Prefill MoE (`SPARK_HY41_PREFILL_MOE_MODE=w4a4`)** on `M >= 129`,
  - Validated shared `FP8 -> FP32` Target+Draft `lm_head` (`SPARK_HY41_TARGET_LM_HEAD_FP8=1`),
  - `KL = 0.000000` speculative decoding.

### 1.2 Wave 13 Quality & Decode Results (`1,989 MHz` Locked)

- **Tier-3 `19,574`-Token Teacher-Forced KLD (`PROFILE=reference`, `state/wave13_ref_tf_compare.json`)**:
  - **`Bounded KLD = 0.057393 nats <= 0.066` PASS** (`p50 = 0.000071`, `JSD = 0.010193`, `TVD = 0.044967`, `signed_mean dNLL = -0.000488`, `top1_flip_rate = 4.79%`).
- **12-Cell `DecodeBench` (`PROFILE=fast`, `T=0.9, top_p=1.0` checkpoint default, `thinking=false`, `state/wave13_decode.json`)**:
  - **12-Cell Geomean**: **`145.71 tok/s` median (`144.21 tok/s` mean)**
  - `structured` `C = 1 / 2 / 4 / 8`: **`139.62 / 232.33 / 393.01 / 639.63 tok/s`** (`ITL p50 = 55.88 / 65.90 / 77.91 / 97.92 ms`)
  - `code` `C = 1 / 2 / 4 / 8`: **`83.11 / 123.72 / 177.60 / 252.15 tok/s`** (`ITL p50 = 60.95 / 78.93 / 106.12 / 137.03 ms`)
  - `prose` `C = 1 / 2 / 4 / 8`: **`33.75 / 59.02 / 87.87 / 139.33 tok/s`** (`ITL p50 = 45.98 / 57.05 / 70.79 / 94.68 ms`)
- **`CopyDrafter(31)` (`T=0.9, top_p=1.0` checkpoint default, `state/wave13_copy_decode.json`)**:
  - `code_edit_24fn`: **`136.84 tok/s`** (`accepted/step = 9.85`, `25` full-31 steps)
  - `json_config_patch`: **`96.50 tok/s`** (`accepted/step = 5.84`)
  - `rag_verbatim_quote`: **`136.40 tok/s`** (`accepted/step = 11.36`, `24` full-31 steps)

### 1.3 Wave 13 Prefill `4K..128K` Results (`1,989 MHz` Locked)

| Context (`prompt_tokens`) | `PROFILE=fast` (`W4A4` MoE) TTFT Med / p95 | `PROFILE=fast` Calibrated `tok/s` (Warm Re-Check) | `PROFILE=reference` (`W4A8` MoE) TTFT Med / p95 | `PROFILE=reference` Calibrated `tok/s` |
| ---: | ---: | ---: | ---: | ---: |
| **`4K` (`4,126`)** | `2.425 s` *(cold)* / **`1.129 s` *(warm, p95 `1.130 s`)*** | `1,874.5` *(cold)* / **`4,360.5 tok/s` *(warm)*** | `1.230 s` / `1.247 s` | **`3,946.0 tok/s`** |
| **`8K` (`8,230`)** | `2.165 s` / `3.288 s` *(warm `2.151 s`, p95 `2.155 s`)* | **`4,240.2 tok/s`** *(warm `4,179.4`)* | `2.377 s` / `2.378 s` | **`3,753.4 tok/s`** |
| **`16K` (`16,414`)** | `4.491 s` / `4.524 s` *(warm `4.475 s`, p95 `4.485 s`)* | **`3,846.4 tok/s`** *(warm `3,825.2`)* | `4.844 s` / `11.237 s` | **`3,522.6 tok/s`** |
| **`32K` (`32,806`)** | `8.939 s` / `15.396 s` | **`3,764.4 tok/s`** | `9.630 s` / `16.751 s` | **`3,473.1 tok/s`** |
| **`64K` (`65,566`)** | `21.000 s` / `23.574 s` | **`3,216.8 tok/s`** | `23.610 s` / `27.305 s` | **`2,887.5 tok/s`** |
| **`128K` (`131,110`)** | `45.408 s` / `46.907 s` | **`2,905.6 tok/s`** | `54.400 s` / `58.909 s` | **`2,439.1 tok/s`** |

---

## 2. Clean-Silicon CUDA-Event Breakdown of `16K` Prefill (`4,292 ms` Pure GPU @ `1,989 MHz`)

Subtracting `182.5 ms` calibrated HTTP + 1-step verify overhead from the warm `16K` TTFT (`4,475 ms`) yields **`4,292 ms` pure prefill execution** (`MAX_NUM_BATCHED_TOKENS = 16,896`, single chunk `M = 16,414`, `m_half = 8,208`). Standalone single-context CUDA-event benchmarks on `spark-f124` (`hy41-tp2` stopped so no second-context UMA page thrashing occurs) account for every millisecond:

| Subsystem (`16,384` tokens, `1,989 MHz` Locked) | Current Wave 13 Time | Roofline / Post-Fix Target | Recoverable Gain (`16K` / `128K`) | Status / Bottleneck Verdict |
| :--- | ---: | ---: | ---: | :--- |
| **1. `374` Dense `W8A8` Projections + FP8 Quant** | `1,173.6 ms` *(`1,020.8 ms` GEMMs @ `sub=0`)* | **`~910 ms`** *(`758.3 ms` GEMMs @ `sub=1024`)* | **`-262 ms` / `-2,100+ ms`** | **Bottleneck #1**: `_run_rowwise_w8a8_gemm_bf16` skips subchunking when `residual is None` |
| **2. `12`-Layer Sparse MLA + `IndexPool` + Non-SP `AG/RS`** | `~1,850 ms` *(incl. `651 ms` `16h` extend + `155 ms` `IndexPool` + `~150 ms` `AG/RS` + non-SP GEMMs)* | **`~1,200 - 1,350 ms`** *(`32h` SP + Zig-Zag `M/2` `IndexPool` + `1,408 B/tok` gather)* | **`-500 ~ -650 ms` / `-6.5 ~ -9.0 s`** | **Bottleneck #2**: All `12` Sparse layers fall back to non-SP full-`M` execution |
| **3. `41`-Layer Routed LatentMoE (`W4A4` / `W4A8`)** | `~785 ms` (`TP=2` `~8` local exp/tok; `1,211 ms` @ `16` local exp/tok) | **`~595 ms`** (`W4A4`) *(or `-25%` on `W4A8`)* | **`-180 ~ -250 ms` / `-1.5 ~ -2.0 s`** | **Bottleneck #3**: Synchronous scattered global `A_sf` / `A_sfa32` load inside inner `ko` loop |
| **4. `30`-Layer SWA `64h` SP MHA (`swa_sink_mha_prefill_bf16_offset`)** | **`253.7 ms`** (`8.46 ms/L`, `108.3 TFLOP/s` eff.) | **`245 ms`** *(physical floor)* | `~0 ms` *(at ceiling)* | **At Roofline**: Keep `128`-thread `2`-CTA/SM kernel (`224`-reg `1`-CTA/SM `128q` tested slower at `12.30 ms/L`) |
| **5. `85x` `4`-Stream `iHC` Boundaries (`M/2 = 8,192`)** | **`206.5 ms`** (`2.43 ms/call`, `84%` raw DRAM BW) | **`180 ms`** *(physical floor)* | `~0 ms` *(at ceiling)* | **At Roofline**: Already `M/2` SP-halved and bandwidth-saturated |
| **Total Pure GPU Prefill (`16,384` tokens)** | **`~4,292 ms` (`3,825 tok/s` cal)** | **`~3,080 - 3,280 ms` (`5,000 - 5,330 tok/s` cal)** | **`-1,010 ~ -1,210 ms` (`+31% ~ +39%`)** | Zero change to `M <= 64` decode (`145.71 tok/s` geomean) |

---

## 3. Four Exact Silicon-Verified Bottlenecks for Wave 14

### Bottleneck #1 (`-262 ms` @ `16K`, `-2,100+ ms` @ `128K`, `0-ULP` Bit-Exact): `_run_rowwise_w8a8_gemm_bf16` Was Not Subchunking When `residual is None`

- **Location**: `overlay/vllm/models/hy_v4_flash/nvidia/sm121_ops.py:2469-2489` (and direct `cutlass_scaled_mm` calls on `kv_b` in `run_swa_sp_full_heads_bf16` at `line 3751` and `try_swa_sink_mha_prefill_bf16` at `line 2861`).
- **Root Cause**: `_run_rowwise_w8a8_gemm_bf16` only applied `_PREFILL_W8A8_SUBCHUNK_M` inside `if residual is not None:`, executing `torch.ops._C.cutlass_scaled_mm(out, xq, w_col, xs, ws_row, bias)` in a single un-subchunked `M = 8,192` / `M = 16,384` launch on `99%` of prefill Dense GEMMs. On `1,989 MHz` GB10 (`24 MiB` L2), wide `M = 8,192` Cutlass tiles thrash L2 and drop to **`79.9 - 101.3 TFLOP/s`**:
  - `30x` SWA `[8192, 3072 -> 18496]` (`qkv + gate_64h`): `11.50 ms` @ `M=8192` (`79.9 TFLOP/s`) vs **`6.20 ms` @ `sub=1024` (`150.7 TFLOP/s`, `-159.0 ms`)**.
  - `30x` SWA `[8192, 16384 -> 3072]` (`o_proj_64h`): `10.09 ms` @ `M=8192` (`81.5 TFLOP/s`) vs **`5.48 ms` @ `sub=1024` (`150.4 TFLOP/s`, `-138.3 ms`)**.
- **Full-Model Dense `W8A8` Subchunk Sweep on `1,989 MHz` GB10 Silicon**:
  - `sub = 0` (monolithic, current): `1,020.8 ms`
  - `sub = 4096`: `827.5 ms`
  - `sub = 2048`: `817.9 ms`
  - `sub = 1536`: `779.2 ms`
  - **`sub = 1024` (Global Optimum)**: **`758.3 ms`** (`77.1%` of `195.5 TFLOP/s` theoretical FP8 Tensor-Core peak)
  - `sub = 768`: `774.1 ms` | `sub = 512`: `810.7 ms`
- **Remedy**: Loop `for s in range(0, rows, mc):` writing directly into `out[s:e]` (`0 B` scratch when `residual is None`, `0-ULP` bit-exact) and set default `SPARK_HY41_PREFILL_W8A8_SUBCHUNK_M=1024`.

### Bottleneck #2 (`-500 ~ -650 ms` @ `16K`, `-6.5 ~ -9.0 s` @ `128K`, `+0.393 GiB/rank`): `12`-Layer Sparse MLA Non-SP Fallback + Causal `IndexPool` `25% / 75%` Skew

- **Location**: `patches/apply_hy41_hooks.py:1766-1779` (`forward_ihc_fused`), `sm121_ops.py:3569` (`can_swa_sp_full_heads`), `compressed_indexer.py:114-240`.
- **Root Cause**: All `12` Sparse MLA layers (`L3, 7, 10, 14, 18, 21, 25, 29, 33, 37, 40, 41`, `32h` total = `16h/rank`) exit `M/2` SP via `[M, 3072]` `sp_allgather_bf16` + `[M, 3072]` `sp_reducescatter_rmsnorm_bf16` (`12,288 B/tok` wire = `1.21 GB` @ `16K`, `9.66 GB` @ `128K`), duplicate `fused_qkv_a_proj` and the entire `FlashCompressedIndexer` (`token_key_projection`, `query_projection`, `head_weight_projection`, `quantize_query`, DeepGEMM `fp8_fp4_paged_mqa_logits`, `select_expand_groups`) on both ranks, and launch `16h x M` `sink_mla_extend_bf16_16h_kernel` (`54.25 ms/L = 651.0 ms / 12L` @ `16K`, gathering `22.0 GB/L` total across the two nodes instead of `11.0 GB/L`).
- **Critical Silicon Finding: Contiguous `M/2` Split Suffers `25% / 75%` Causal Triangular Skew**:
  - Measured `FlashCompressedIndexer` scoring + `topk` on `1,989 MHz` silicon:
    - `M = 16,384`: `full = 12.92 ms/L` (`155.1 ms / 12L`) vs contiguous `R0 [0:8K) = 8.56 ms/L`, `R1 [8K:16K) = 4.20 ms/L` (note: `chunk = logits_budget // width` boundary changes DeepGEMM tile schedule).
    - `M = 65,536`: `full = 68.14 ms/L` (`817.7 ms / 12L`) vs contiguous `R0 [0:32K) = 19.96 ms/L` (`25%` work), **`R1 [32K:64K) = 47.93 ms/L` (`75%` work -> `575.2 ms / 12L`, only `1.42x` speedup)**!
    - Likewise on `sink_mla_extend_bf16` @ `16K`: `32h_SP_M8192_R0 = 33.76 ms/L` (`405.1 ms`) vs `32h_SP_M8192_R1 = 38.69 ms/L` (`464.3 ms`).
  - **Why**: $\int_0^{M/2} t\,dt = \tfrac{1}{8}M^2$ (`25%`) vs $\int_{M/2}^M t\,dt = \tfrac{3}{8}M^2$ (`75%`).
  - **Fix (`SPARK_HY41_SPARSE_SP_FULL_HEADS=1`)**:
    1. Gather `12` Sparse layers' peer FP8 shards (`+402 MiB = +0.393 GiB/rank`: `q_b [8192,1536]`, `linear_gate [8192,3072]` co-located with `qkv_a [2112,3072]`, joint-scale `o_proj [3072,8192]`, `W_UK [32,512,192]`, `W_UV [32,256,512]`, `W_KV_MHA [512,14336]`, `sinks [32]`).
    2. Run local `M/2` `qkv_gate_32h`, `mrope_norm`, `q_b_32h + rope`, and `indexer.token_key_projection + norm`; exchange one packed `[m_half, 704]` (`kv_c[512] | k_pe[64] | idx_key[128]`, `1,408 B/tok` = **`-88.5%` wire**) via `sp_allgather_bf16`.
    3. Update `kv_cache` and `IndexPool` `k_cache/tail_cache` identically on both ranks. For `IndexPool` query scoring (`M >= 8,192`), either gather lightweight quantized query `[m_half, 32, 128]` FP8 + `weights [m_half, 32]` (`4,224 B/tok`) or assign **Complementary Quarter-Split** (`Rank 0`: `[0 : M/4)` U `[3M/4 : M)`, `Rank 1`: `[M/4 : 3M/4)`, giving **`50.0% / 50.0%`** exact causal balance: $\tfrac{1}{8} + \tfrac{3}{8} = \tfrac{4}{8}$ on both ranks -> true **`2.00x`** `IndexPool` speedup!), and gather the `<= num_reqs * 32` `topk_snapshot` tail rows (`<= 256 KB`) on `L25, 29, 33, 37, 41`.
    4. Run `32h` `swa_sink_mha_prefill_bf16_offset(win=2048)` when `seq <= 2048` or `32h` `mla_uk_cat -> sink_mla_extend_bf16 -> mla_uv` when `seq > 2048`, followed by unified `K=8192` `fused_sigmoid_gate_mul_fp8_quant_bf16` + subchunked `W8A8` `o_proj` + `post_proj_norm` (`0` `[M, 3072]` ReduceScatter).

### Bottleneck #3 (`-180 ~ -250 ms` @ `16K`, `0-ULP` Bit-Exact, `0 B` Spills): Synchronous `A_sf` / `A_sfa32` Global DRAM Stalls in `moe_w4a4_bn128_hy41_kernel` & `moe_w4a8_mxf8_1x_bn128_hy41_kernel`

- **Location**: `csrc/hy41_sm121_ops.cu:14050` (`moe_w4a4_bn128_hy41_kernel`) and `14331` (`moe_w4a8_mxf8_1x_bn128_hy41_kernel`).
- **Root Cause**: Inside `issue_stage(stg, ko)`, warps 6-7 issued a synchronous scattered `uint32_t` (`W4A4`) or `uint16_t` (`W4A8`) global load directly into shared memory (`smSFA[stg][sr] = *reinterpret_cast<...>(A_sf + ...)`) on **every `ko` iteration** (`24` times in `W13`, `12` times in `W2`), stalling the 3-stage `cp.async` pipeline on full LPDDR5X latency every `K=64` step.
- **Silicon Proof (`moe_w4a4_bm64_preload_sfa_kernel` vs `BM=128`)**:
  - Preloading all `K_STEPS` into `__shared__ __align__(16) uint32_t smSFA_all[64][K_STEPS]` (`6 KiB` for `W13`, `3 KiB` for `W2`) **once before the `ko` loop** via coalesced `16 B` `cp.async` compiles to **`102 / 105` registers, `26.6 / 23.6 KiB` SMEM (`2` CTAs/SM = `16` warps/SM), `0 B` stack, `0 B` spills**, verifies **`exact_0ULP = True`**, and reduces pure GEMM time from **`29.54 -> 22.08 ms/L` (`-25.3%`)**, outperforming `BM=128, BN=128` (`27.69 ms/L`, which drops to `1` CTA/SM at `153` registers).
  - **Alignment Requirement for `W4A8` `W2`**: In `moe_w4a8_mxf8_1x_bn128_hy41_kernel<768, false>`, `SFA32_COLS = 768 / 32 = 24` (`8 B`-aligned for odd rows, not `16 B`), whereas `W2` rows `[m_off .. m_off + 63]` are contiguous in `Out_a2_sfa32` and `m_off` is a multiple of `64` (`m_off * 24` is `1,536 B`-aligned). Therefore `IS_W2` in `W4A8` preloads `64 * 24 = 1,536 B` as `96` contiguous `16 B` `cp.async` vectors (`idx < 96`) directly from `A_sfa32 + m_off * 24`.

### Bottleneck #4 (`0 s` Steady Cost, Eliminates `1.3 s - 6.5 s` Cold First-Request TTFT Spikes): Post-KV `M > 2,048` Prefill Kernel Warmup

- **Location**: `overlay/vllm/models/hy_v4_flash/nvidia/startup_accel.py:422-426`.
- **Root Cause**: `run_profile_adaptive_verification_hy41` only pre-warms `warm_n in (8, 16, 32)`. On the first `>= 4K` HTTP request, Triton (`FlashCompressedIndexer` `HAS_YTREE=False` kernels), DeepGEMM (`fp8_fp4_paged_mqa_logits`), and `cutlass_scaled_mm` JIT/load on the critical TTFT path (`4K` cold `2.425 s` vs warm **`1.124 s` = `4,382.5 tok/s`**; `32K` cold `15.396 s` vs warm **`8.939 s`**).
- **Remedy**: Once `SUBCHUNK_M = 1024` unifies all Cutlass prefill shapes, a single `~0.5 s` `num_tokens = 2,560` (`context_len > 2,048`) dummy pass in `startup_accel.py` pre-warms every `sub=1024` Cutlass kernel, `moe_prefill_w4a4/w4a8`, `sink_mla_extend_bf16`, and `FlashCompressedIndexer` DeepGEMM kernel before `/health` opens.
