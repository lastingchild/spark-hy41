# Wave 17.3: SparkSpec T5 Depth-2 Binary Bush, Generalized 7-Hop `parent_pack` Walk & Release-Baked GB10 TP=2 AdaptiveVerification Preset

- **Branch / Head**: `origin/wave17.3` (based on Wave 17.2 `abc6881`)
- **Hardware & Clocks**: `2x NVIDIA DGX Spark (GB10, SM121a)`, `TP=2`, locked `GPU 2,000 MHz` (`1,989/1,995 MHz` PLL) / `CPU 3,000 MHz` (`2,808 MHz`), `CPT v3` sidecar `dfly21_override.safetensors` (`sha256=fb19acd9db6601ec`).
- **Optimization Target**: Checkpoint default stochastic serving **`T = 0.9, top_p = 1.0`** (`T = 0.0` used solely for bit-exactness / lossless verification).
- **Build & Pre-Silicon Gates**:
  - **Zero-Spill Gate**: `160/160` AOT SM121 CUDA kernels in `/opt/spark-hy41/native/hy41_sm121_ops.so` verified `STACK = 0, LOCAL = 0` (`0 B` register spill; `state/wave17_3_runtime_spills.txt`).
  - **GPU Numerical Parity**: `tools/test_sm121_kernels.py` `30/30` PASSED on real GB10 silicon (including 4-arg and 5-arg `dfly_extract_alt1_top2_pack` with `alt1_top2_id_out`).
  - **Unit & Regression Suites**: `tools/test_wave9c_startup.py` (including `test_av_preset_curve_loader` with monotonicity, clock-scaling, custom JSON, and `M=8->16` anti-cliff guards) and `tools/test_wave17_3_sparkspec.py` Gates 1–7 (`18,816`-trajectory 2-depth Plackett-Luce filtration `KL < 1e-13`, `0-ULP` generalized 7-hop `parent_pack` walk & KV compaction across `{T0..T7}`, Korean-free check) ALL PASSED.

---

## 1. Wave 17.3 Architecture & Test-Suite Fixes

- **Zero-Byte Generalized 7-Hop `parent_pack` Ancestor Walk (`overlay/`, `patches/apply_hy41_hooks.py`)**: Replaces special-cased depth-1/depth-2 ancestor branching in `SWA`, `IndexPool Prepare/Expand`, and `FlashEngram` with a unified 7-hop 4-bit-nibble `parent_pack` walk inside the existing 8-word (`int32[max_slots, 8]`) step-state descriptor (`0` extra state bytes, `0` extra CUDA graphs).
- **5-Arg `dfly_extract_alt1_top2_pack` (`csrc/hy41_sm121_ops.cu`)**: Extracts `alt1_top2_id_out` in registers alongside `alt1_id_out` and `alt1_margin_out` (`0` extra DRAM reads, `0 B` spill).
- **Test-Suite Fixes (`tools/test_wave17_3_sparkspec.py`)**:
  1. Fixed temp-tree cleanup path `parents[4] -> parents[3]` in Gates 1 and 2 so cleanup targets only the temporary vLLM tree rather than `/tmp`.
  2. Calibrated Gate 5 `borderline_T0_vs_T5` logits (`[2.60, 0.98, ...]`) so `root_multi_ok == False` genuinely tests blocking `{T5, T6, T7}` under `ENABLE_DCS=1`.
  3. Updated Gate 6 compaction check to verify strictly-sequential hazard-free ordering across `{T1..T7}` plus disjoint `{src} cap {dst}` across `{T5, T6, T7}`, and fixed `w17.register_raw_tensor_storage` helper call.

---

## 2. Direct `T5=1 vs T5=0` Silicon A/B & Discovery of Boot-Time AV Slope Jitter

- **`T = 0.0` Bit-Exactness**: `1,152 / 1,152` greedy tokens (`p_b`, `prose_fixed`, `code_fixed`) verified 100% bit-identical between `SPARK_HY41_SPARKSPEC_T5=1` and `T5=0` (`state/wave17_3_direct_ab_t5_{on,off,on_matched}.json`).
- **AV Boot-Jitter Confounder**: Direct A/B restarts exposed significant single-boot AdaptiveVerification profiling variance (`verify(1->2)` `+0.41 ms` vs `+0.96 ms`), swinging `prose C=1` by `±2.7 tok/s` between identical container boots.
- **Matched-Curve `T5` Verdict at `T = 0.9`** (`max_tokens=512`, `top_p=1.0`, identical baked AV curve; `state/wave17_3_baked_{t5off,t5on_a35,t5off_prob1}.json`):

| Cell (`T=0.9`, `512` tok, identical AV curve) | **`T5=0, TOPK_PROB=0`** | `T5=1, alpha=0.35` | `T5=0, TOPK_PROB=1` |
|---|---:|---:|---:|
| `prose C=1` (`n=3`) | **`39.05`** (`itl 47.3 ms`, `acc 1.894`) | `38.40` (`itl 48.0 ms`, `acc 1.874`) | `38.79` (`itl 48.0 ms`, `acc 1.883`) |
| `prose C=2` (`n=2`) | `63.21` (`itl 58.9 ms`, `acc 1.862`) | `62.71` (`itl 59.0 ms`, `acc 1.890`) | **`63.34`** (`itl 59.0 ms`, `acc 1.901`) |
| `prose C=4` (`n=1`) | `102.49` (`itl 66.9 ms`, `acc 1.779`) | `102.64` (`itl 67.0 ms`, `acc 1.769`) | **`104.25`** (`itl 67.0 ms`, `acc 1.803`) |
| `code C=1` (`n=2`) | **`67.72`** (`acc 3.850`, `q 6.93`) | `57.09` (`acc 3.209`, `q 6.44`) | `58.81` (`acc 3.356`, `q 6.92`) |
| `structured C=4` (`n=1`) | **`408.60`** (`itl 76.1 ms`) | `384.61` (`itl 78.9 ms`) | `405.39` (`itl 77.1 ms`) |

- **Default Decision**: At `q_len <= 8` (`MAX_Q=8`), depth-2 `T5` (`1+2+4+1`) reallocates `4` of `7` draft slots to breadth, truncating the linear trunk to depth `3` (`<= 4` tokens/step) and hurting `T=0.9` prose (`-1.7%`), code, and structured throughput even under tight `alpha_ema < 0.35` gating. Wave 17.3 therefore ships with **`SPARK_HY41_SPARKSPEC_T5=0` (opt-in)** while keeping the 7-hop `parent_pack` walk, 5-arg CUDA op, and `T5/T6/T7` kernels 100% intact for opt-in use or future `MAX_Q > 8` expansion.

---

## 3. Release-Baked Strictly Concave GB10 TP=2 AV Preset (`SPARK_HY41_AV_PRESET_CURVE=auto`)

To eliminate both `4.7 s` cold boot AV profiling and `±2.7 tok/s` boot-to-boot slope jitter, Wave 17.3 bakes a release-pinned GB10 TP=2 cost curve into `overlay/vllm/models/hy_v4_flash/nvidia/startup_accel.py` (`resolve_av_preset_curves_hy41` + `scale_av_curves_hy41`), loading in **`0.26 s`** with automatic live `M=64` proportional clock scaling (`scale=0.996..1.012` at locked `1,989 MHz`; automatically adapts when running unlocked).

### Iterative Silicon Calibration (`2048` tok, `T=0.9, top_p=1.0`, `CPT v3`)

1. **v1 Piecewise Preset (`state/wave17_3_decode_v1_preset.json`)**: Flattened `M=1..8` (`1.5x` effective) and reconnected to the 41-run median at `M=16`. Set new highs on `structured C=1..8` (`141.8 / 250.1 / 388.7 / 655.2`), `prose C=4` (`97.5`), and `code C=8` (`264.4`), but introduced an artificial `M=8->16` slope cliff (`+5.06 ms` vs hardware `+3.56 ms`, `x2.6 = 1.31..1.96 ms/tok`), over-pruning `code C=2` (`115.9`, `itl 73.0 vs 78.0 ms`) and `code C=4` (`158.6`).
2. **20-Point Cliff-Free A/B (`state/wave17_3_cand_{coup20,hw20}.json`, `2048` tok, `T=0.9`)**: Tested zero-parameter `512`-expert `top-16` coupon-collector (`cand_coup20`) vs strictly concave 41-run GB10 median (`cand_hw20`), both populating all 20 captured FULL CUDA Graph sizes `[1,2,3,4,5,6,7,8,10,...,64]`:
   - Removing the `M=8->16` cliff in `cand_hw20` immediately lifted **`code C=2` to `124.9 tok/s` (`+7.8%` vs v1, `itl 78.0 ms`)**, **`prose C=4` to `98.0 tok/s`**, and **`prose C=2` to `61.2 tok/s`**.
   - Adding explicit `M=5, 6, 7` entries caused `code C=1` to cut off early at `M=6..7` (`itl 58.1..59.0 ms`, `75.5..78.1 tok/s`) instead of batching up to `M=8` (`itl 60.0 ms`, `82+ tok/s`).
3. **Final v2 Strictly Concave 41-Run GB10 Median (`_GB10_TP2_AV_PRESET_VERIFY_CURVE`)**:
   - Retains exact 41-run locked-clock medians at `M = {1, 2, 4, 8, 16, 32, 64}` (`25.942, 26.639, 27.896, 29.436, 32.998, 37.170, 44.867 ms`) and tail `96..2048`.
   - Removes single-bucket non-concave profiling spikes (`M=10: 31.000 -> 30.350`, `M=56: 44.050 -> 42.800`) with zero `M=8->16` cliff (guarded in `test_wave9c_startup.py`).
   - Preserves the native powers-of-two grid `[1, 2, 4, 8]` below `M=8` so `code C=1` keeps full `M=8` streak coverage (`itl 60.0 ms`).

---

## 4. Official 12-Cell `DecodeBench` (`max_tokens=2048`, `T=0.9`, `top_p=1.0`, `1,989 MHz` Locked)

State snapshot: `state/wave17_3_decode.json` (`PROFILE=fast`, `CPT v3` `sha256=fb19acd9db6601ec`, `t5=0`, `av_preset=auto` v2, `topk_prob=0`, `C=1` `n=10`, `C=2` `n=5`, `C=4/8` `n=1`, `thinking=false`, `scale=1.012`, `0.26 s` AV init).

| Prompt | `C=1` agg (`W16.1 -> W17 -> W17.2 -> W17.3`) | `C=2` agg (`W16.1 -> W17 -> W17.2 -> W17.3`) | `C=4` agg (`W16.1 -> W17 -> W17.2 -> W17.3`) | `C=8` agg (`W16.1 -> W17 -> W17.2 -> W17.3`) |
|---|---:|---:|---:|---:|
| `structured` | `141.4 -> 141.3 -> 141.5 ->` **`142.4`** (`sd=0.7`, `itl 54.9`) | `241.2 -> 245.4 -> 234.7 ->` **`245.4`** (`med 249.4`, **`+4.5%`**) | `374.6 -> 375.8 -> 378.6 ->` **`380.9`** (`itl 79.4`, **`+0.6%`**) | `636.7 -> 587.5 -> 651.2 -> 628.5` (`n=1`, `itl 97.5`) |
| `code` | `82.8 -> 82.2 -> 83.8 ->` **`82.1`** (`sd=2.4`, `itl 60.0`) | `123.7 -> 118.6 -> 123.3 ->` **`123.3`** (`sd=3.1`, `itl 77.0`, **`+6.4%`** vs v1) | `180.9 -> 175.7 -> 172.0 ->` **`174.7`** (`itl 105.0`, **`+1.6%`** vs W17.2) | `254.8 -> 258.6 -> 254.2 -> 252.3` (`ps 35.0`, `n=1`) |
| `prose` | `37.4 -> 38.6 -> 38.2 ->` **`38.3`** (`med 38.4`, `sd=0.6`, `itl 47.1`) | `60.9 -> 59.7 -> 61.4 -> 59.9` (`med 60.4`, `ps 31.2`, `itl 59.1`) | `93.6 -> 96.7 -> 91.1 ->` **`98.7`** (**`+8.4%`** vs W17.2, **new record**, `itl 72.0`) | `138.7 -> 139.2 -> 142.0 -> 137.7` (`n=1`, `itl 98.0`) |

- **Quick Prefill Sanity (`1,989 MHz` Locked, `state/wave17_3_prefill_quick.json`)**:
  - `4,096 tok`: TTFT med `1.119 s`, calibrated med **`4,374.3 tok/s`**.
  - `16,384 tok`: TTFT med `3.757 s`, calibrated med **`4,583.4 tok/s`** (in parity with Wave 17.2 `3.757 s / 4,590.5 tok/s`).
- **Wave 19 Merge Readiness**: `origin/wave17.3` (decode/SparkSpec 7-hop `parent_pack` + release-baked deterministic GB10 TP=2 AV preset) and `origin/wave18.3` (`3b6ebb5`, prefill W8A8 fused residual + Track B) are clean, zero-spill, and independently verified for Wave 19 integration.
