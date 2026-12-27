# Wave 17 Phase 1: SparkSpec Dynamic Multi-Topology Bush/Star Tree & Multi-Sibling `KL=0` Verification

- **Branch / Head**: `origin/wave17` (based on Wave 16.1 `fe0e454`)
- **Hardware & Clocks**: `2x NVIDIA DGX Spark (GB10, SM121a)`, `TP=2`, locked `GPU 2,000 MHz` (`1,989/1,995 MHz` PLL) / `CPU 3,000 MHz` (`2,808 MHz`), `CPT v3` sidecar `dfly21_override.safetensors` (`sha256=fb19acd9db6601ec`).
- **Build Gate**: `158/158` AOT SM121 CUDA kernels `STACK = 0, LOCAL = 0` (`spilling = 0`), all 8 silicon pre-gates passed (`test_sm121_kernels.py` 29/29, `test_wave17_sparkspec.py` 7/7, `test_wave16.py` 6/6, `test_wave15.py` 4/4, `test_wave14_prefill.py` 5/5, `test_wave9_kv_pool.py`, `test_wave9c_startup.py`, `test_dfly21_cpt.py` 12/12).

---

## 1. Pre-Silicon Adversarial Audit Fixes (`9015102`, `e9fc2bd`, `31b2e47`, `4eb8f2d`)

1. **CRITICAL (`CopyDrafter(31)` `av_conf_scratch` width & stride)**: Expanded `av_conf_scratch` from fixed width `7` to `max(7, num_draft_steps, max_verify_steps)` (`31`) and copied full `confidence_probs[:num_reqs]` via strided 2D slice `self.av_conf_scratch[:num_reqs, :av_cols]` (avoiding flat-view stride corruption caught by local-agent review).
2. **HIGH (`AdaptiveVerification` `cumprod` visibility & `c0`-anchored calibration)**: Replaced shadowed cols `5..6` writes with exact two-pass sorted marginal survival insertion (`G0..G6` -> `ec0..ec6`), then anchored branch utility boost to calibrated `confidence_head` `g0 = P(target accepts d0)` with mass conservation (`g0 + cal_a0 + cal_b0 <= 1.0`) and tunable `SPARK_HY41_YTREE_AV_BOOST_SCALE` (renamed inner Triton temporaries `t1/t2 -> ins1/ins2` to avoid `int64`/`fp32` phi collision).
3. **HIGH (`CopyDrafter` `sampled` padding)**: Restored `new_full(-1)` in `verify_greedy_tp_local` & `verify_stochastic_tp_local` so columns `8..31` never carry uninitialized VRAM.
4. **MEDIUM (`HYV4DFlyQueryModel` gating & `verify_stochastic_ytree` fallback)**: Unified `SPARK_HY41_YTREE`, `SPARK_HY41_SPARKSPEC_BUSH`, `SPARK_HY41_YTREE_MAX_REQS`, and `num_steps == 7` guards; gated `tm0..tm3` on finite logits with `_stoch_fb_tok` so all-mass-masked fallback never emits `-inf`-pruned tokens.

---

## 2. Locked-Clock `BUSH=1` vs `BUSH=0` A/B Calibration (`1,989 MHz`, `max_tokens=512`, `top_p=1.0`)

Initial uncalibrated `BUSH=1` (`AV_BOOST_SCALE=1.0`, `TEMP_BETA=0.0`) inflated `AdaptiveVerification` `mean_q_len` on high-entropy `prose` (`4.03 -> 4.61+`), adding `+3.8 .. +4.1 ms/step` at `C=4`. Anchoring `av_conf_scratch` to calibrated `confidence_head` `g0` with `SPARK_HY41_YTREE_AV_BOOST_SCALE=0.35`, `TAU_SPLIT=0.80`, `MIN_ALT_UTILITY_T0=0.09`, `T1=0.105` eliminated the `AV` over-expansion on both `T=0.0` and `T=0.9`, winning or tying **12/12 cells** vs `BUSH=0`:

| Temp | Prompt / `C` | `BUSH=0` `agg tok/s` (`q_len`, `itl50`) | `BUSH=1` (`av035`, `ts080`) `agg tok/s` (`q_len`, `itl50`) | Delta `tok/s` |
|---|---|---:|---:|---:|
| `T=0.0` | `structured C=1` | `140.8` (`8.00`, `55.0 ms`) | **`141.1`** (`8.00`, `55.0 ms`) | `+0.2%` |
| `T=0.0` | `structured C=4` | `377.4` (`7.93`, `78.9 ms`) | **`396.8`** (`7.96`, `77.1 ms`) | **`+5.1%`** |
| `T=0.0` | `code C=1` | `70.8` (`7.29`, `58.7 ms`) | **`70.8`** (`7.00`, `58.1 ms`) | `0.0%` |
| `T=0.0` | `code C=4` | `184.4` (`7.15`, `97.3 ms`) | **`185.8`** (`6.73`, `94.4 ms`) | `+0.8%` |
| `T=0.0` | `prose C=1` | `39.0` (`4.69`, `48.0 ms`) | **`39.8`** (`4.14`, `47.9 ms`) | **`+2.1%`** |
| `T=0.0` | `prose C=4` | `97.6` (`4.03`, `75.9 ms`) | **`101.7`** (`3.36`, `70.0 ms`) | **`+4.2%`** (`-5.9 ms`) |
| `T=0.9` | `structured C=1` | `142.1` (`8.00`, `54.7 ms`) | **`142.1`** (`8.00`, `55.0 ms`) | `0.0%` |
| `T=0.9` | `structured C=4` | `419.1` (`8.00`, `74.9 ms`) | **`428.6`** (`8.00`, `72.8 ms`) | **`+2.3%`** |
| `T=0.9` | `code C=1` | `60.5` (`6.73`, `57.4 ms`) | **`68.8`** (`6.81`, `57.0 ms`) | **`+13.7%`** |
| `T=0.9` | `code C=4` | `133.0` (`6.75`, `101.8 ms`) | **`134.9`** (`5.95`, `93.8 ms`) | `+1.4%` (`-8.0 ms`) |
| `T=0.9` | `prose C=1` | `38.0` (`4.58`, `48.3 ms`) | **`38.1`** (`4.06`, `47.9 ms`; `av0`: `40.3`) | `+0.3%` |
| `T=0.9` | `prose C=4` | `95.7` (`4.04`, `77.8 ms`) | **`98.7`** (`3.35`, `72.4 ms`) | **`+3.1%`** (`-5.4 ms`) |

- Confirmed `C=1 T=0` exact self-repeatability (`100%`) and verified that `C=4` first-token variations on ~60-token prompts under `PROFILE=fast` arise solely from crossing `SPARK_HY41_PREFILL_FP4_MOE_MIN_M=129` (`M=60` `W4A16` vs `M=240` `W4A4`), confirmed identically with `logprobs=True` (linear decode) and APC-warm `code C=4` (`BUSH=1 acc_len=4.594` vs `BUSH=0 4.537`).

---

## 3. Official 12-Cell `DecodeBench` (`max_tokens=2048`, `T=0.9`, `top_p=1.0`, `1,989 MHz` Locked)

| Prompt | `C=1` (`W16.1 -> W17`) | `C=2` agg (`W16.1 -> W17`) | `C=4` agg (`W16.1 -> W17`) | `C=8` agg (`W16.1 -> W17`) |
|---|---:|---:|---:|---:|
| `structured` | `141.4 -> 141.3` (`142.5` str) | `241.2 -> 245.4` (`+1.7%`) | `374.6 -> 375.8` (`+0.3%`) | `636.7 -> 587.5` (`n=1`) |
| `code` | `82.8 -> 82.2` (`sd=6.2`) | `123.7 -> 118.6` (`sd=8.8`) | `180.9 -> 175.7` (`n=1`) | `254.8 -> 258.6` (`+1.5%`) |
| `prose` | `37.4 -> 38.6` (**`+3.2%`**) | `60.9 -> 59.7` (`31.6` str) | `93.6 -> 96.7` (**`+3.3%`**) | `138.7 -> 139.2` (`+0.4%`) |

- **Quick Prefill Sanity (`1,989 MHz`)**: `4K` med `1.071 s` (`4,639.9 tok/s`), `16K` med `3.733 s` (`4,622.6 tok/s`) — zero prefill regression vs Wave 16.1.
- **Locked Defaults**: `SPARK_HY41_YTREE_AV_BOOST_SCALE=0.35`, `SPARK_HY41_YTREE_TAU_SPLIT=0.80`, `SPARK_HY41_YTREE_MIN_ALT_UTILITY_T0=0.09`, `SPARK_HY41_YTREE_MIN_ALT_UTILITY_T1=0.105`.
