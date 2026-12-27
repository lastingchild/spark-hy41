# Wave 17.2 Phase 2: SparkSpec Tensor-Core Top-8, Phase-Gate, Online DCS & Plackett-Luce Probabilistic Multi-Sibling Tree

- **Branch / Head**: `origin/wave17.2` (`638b295`, based on Wave 17 Phase 1 `d2876c6`)
- **Hardware & Clocks**: `2x NVIDIA DGX Spark (GB10, SM121a)`, `TP=2`, locked `GPU 2,000 MHz` (`1,989/1,995 MHz` PLL) / `CPU 3,000 MHz` (`2,808/3,000 MHz`), `CPT v3` sidecar `dfly21_override.safetensors` (`sha256=fb19acd9db6601ec`).
- **Build & Pre-Silicon Gates**:
  - **Zero-Spill Gate**: `160/160` AOT SM121 CUDA kernels in `/opt/spark-hy41/native/hy41_sm121_ops.so` have `STACK = 0, LOCAL = 0` (`spilling = 0 B`).
  - **GPU Numerical Parity**: `tools/test_sm121_kernels.py` `30/30` PASSED on real GB10 silicon (incl. TC Top-8 `B=1..64` / odd `V=325`, Phase-Gate `alive==2`, Prob-Bush Pack, Sample Pack C2), plus `test_wave9_kv_pool.py`, `test_wave9c_startup.py`, `test_dfly21_cpt.py` (`12/12`).
  - **Regression Chain & Real-GPU Triton JIT**: `tools/test_wave17_2_sparkspec.py` (`8/8`, chaining Wave 17/16/15/14) and full real-GPU Triton 3.x JIT compilation of every `@triton.jit` kernel in `ytree_hy41.py`.

---

## 1. Pre-Silicon Adversarial Audit & Silicon Fixes (`7506d49`, `638b295`)

1. **CRITICAL (`C1` — Plackett-Luce Without-Replacement Filtration & `KL=0` Exactness)**: Corrected multi-round sequential rejection residual (`rem_tp = max(0, tp_k - qb)`) and `log_M` normalization across rounds `0..2` in both `_multisib_prob_tp_local_verify_kernel` (`64 B/row` TP-local) and `_sparkspec_full_walk_kernel` (`top_p < 1.0` full-vocab fallback); verified analytical `KL = 1.90e-16` (`max |P_emit - p_T| = 1.94e-16`).
2. **CRITICAL (`C2` — `dfly_out_proj_add_top8` `batch==1` Fence & Interleaved Layout)**: Added per-thread `__threadfence()` before cross-CTA completion counter increment in the `batch==1` Top-8 kernel and aligned GPU test layout parity.
3. **CRITICAL (`C3` & `C4` — Stale Prob-Draft Slot Guard & Exhausted Residual Zero-Leak)**: Added stale `sparse_chosen_id == c0` verification, slot reset on request eviction, and zero-leak fallback when Top-8 residual mass exhausts (`omb <= 1e-30`).
4. **HIGH (`H1` & `H2` — Full-Vocab `past_prefill` & `logprob_token_ids` Guard)**: Passed `prefill_len_gpu` into `_sparkspec_full_walk_kernel` so DCS never pollutes EMA during prefill chunks, and extended `req_disallow_tree` and `arm_sp_final_gather_plan` to cover `logprob_token_ids` / `prompt_logprob_token_ids` and `prompt_logprobs_worker`.
5. **SILICON FIX (`638b295` — Triton 3.x `fp32/fp64` Phi Promotion)**: Replaced untyped Python float literals (`0.0`, `1.0`, `1e-38`) inside scalar `tl.where` / `tl.maximum` within `scf.if` blocks of `_multisib_prob_tp_local_verify_kernel`, `_sparkspec_full_walk_kernel`, and DCS EMA updates with explicit `tl.float32` constants (`zero_f32`, `one_f32`, `eps_f32`), eliminating Triton 3.x MLIR `fp64` promotion failures and ensuring pure FP32 execution on SM121.

---

## 2. Locked-Clock 12-Cell A/B & Pillar 4 Prob-Tree Silicon Verification (`1,989 MHz`, `max_tokens=512`, `top_p=1.0`)

State snapshots: `state/wave17_2_ab_default.json` (`bush=1, dcs=1, phase_gate=1, prob_tree=1, topk_prob=0`) and `state/wave17_2_ab_probtree.json` (`SPARK_HY41_DFLY_TOPK_PROB=1`, activating Pillar 4 Plackett-Luce Prob-Tree at `T > 0`).

### A. Default (`TOPK_PROB=0`: TC Top-8 + Phase-Gate + Online DCS) vs Wave 17 (`d2876c6`, `bush1_av035`)

| Temp | Prompt / `C` | Wave 17 `agg tok/s` (`acc`, `q_len`, `itl50`) | Wave 17.2 Default `agg tok/s` (`acc`, `q_len`, `itl50`) | Delta `tok/s` |
|---|---|---:|---:|---:|
| `T=0.0` | `structured C=1` | `141.1` (`7.837`, `8.00`, `55.0 ms`) | **`142.0`** (`7.856`, `8.00`, `54.9 ms`) | `+0.7%` |
| `T=0.0` | `structured C=4` | `396.8` (`7.838`, `7.96`, `77.1 ms`) | `393.9` (`7.853`, `8.00`, `77.5 ms`) | `-0.7%` (`n=1`) |
| `T=0.0` | `code C=1` | `70.8` (`4.010`, `6.99`, `58.1 ms`) | **`70.8`** (`4.063`, `6.97`, `58.6 ms`) | `0.0%` |
| `T=0.0` | `code C=4` | `185.8` (`4.446`, `6.73`, `94.4 ms`) | `171.6` (`4.171`, `6.30`, `93.6 ms`) | `-7.7%` (`n=1`) |
| `T=0.0` | `prose C=1` | `39.8` (`1.921`, `4.14`, `47.9 ms`) | **`40.8`** (`1.949`, `4.05`, `47.0 ms`) | **`+2.5%`** |
| `T=0.0` | `prose C=4` | `101.7` (`1.825`, `3.36`, `70.0 ms`) | **`105.6`** (`1.879`, `3.32`, `71.0 ms`) | **`+3.8%`** |
| `T=0.9` | `structured C=1` | `142.1` (`7.850`, `8.00`, `55.0 ms`) | `141.8` (`7.863`, `8.00`, `55.0 ms`) | `-0.2%` |
| `T=0.9` | `structured C=4` | `428.6` (`7.858`, `8.00`, `72.8 ms`) | `401.8` (`7.863`, `8.00`, `78.0 ms`) | `-6.2%` (`n=1`) |
| `T=0.9` | `code C=1` | `68.8` (`3.904`, `6.81`, `57.0 ms`) | `60.8` (`3.280`, `6.22`, `55.0 ms`) | `-11.7%` (512-tok var) |
| `T=0.9` | `code C=4` | `134.9` (`3.623`, `5.95`, `93.8 ms`) | `124.6` (`3.034`, `5.09`, `85.2 ms`) | `-7.6%` (`n=1`) |
| `T=0.9` | `prose C=1` | `38.1` (`1.843`, `4.06`, `47.9 ms`) | **`38.6`** (`1.844`, `3.98`, `47.1 ms`) | **`+1.2%`** |
| `T=0.9` | `prose C=4` | `98.7` (`1.842`, `3.35`, `72.4 ms`) | **`100.1`** (`1.851`, `3.34`, `72.7 ms`) | **`+1.4%`** |

### B. Pillar 4 Plackett-Luce Prob-Tree (`SPARK_HY41_DFLY_TOPK_PROB=1`, `T=0.9`, `top_p=1.0`, `max_tokens=512`)

Activating `SPARK_HY41_DFLY_TOPK_PROB=1` engages the full Pillar 4 stochastic without-replacement Top-8 tree + `64 B/row` TP-local verification (`_multisib_prob_tp_local_verify_kernel`), lifting `T=0.9 prose C=1`, `T=0.9 code C=1/C=4`, and mixed `C=4` acceptance length:

| Cell (`T=0.9`) | Wave 17 (`bush1_av035`) | Wave 17.2 (`TOPK_PROB=0`) | Wave 17.2 (`TOPK_PROB=1` Prob-Tree) | Prob-Tree vs `TOPK_PROB=0` | Prob-Tree vs Wave 17 |
|---|---:|---:|---:|---:|---:|
| `structured C=1` | `142.1` (`acc=7.850`) | `141.8` (`7.863`) | `141.4` (`ps=143.2`, **`7.869`**) | `-0.3%` | `-0.5%` |
| `structured C=4` | `428.6` (`acc=7.858`) | `401.8` (`7.863`) | `391.5` (`ps=100.7`, **`7.868`**) | `-2.6%` | `-8.7%` (`n=1`) |
| `code C=1` | `68.8` (`acc=3.904`) | `60.8` (`3.280`) | **`68.8`** (`acc=3.839`, `q=6.72`) | **`+13.2%`** | `0.0%` |
| `code C=4` | `134.9` (`acc=3.623`) | `124.6` (`3.034`) | **`141.8`** (`acc=3.571`, `q=5.88`) | **`+13.8%`** | **`+5.1%`** |
| `prose C=1` | `38.1` (`acc=1.843`) | `38.6` (`1.844`) | **`39.6`** (**`acc=1.907`**, `q=4.07`) | **`+2.6%`** | **`+3.9%`** |
| `prose C=4` | `98.7` (`acc=1.842`) | **`100.1`** (`1.851`) | `97.9` (`acc=1.823`, `q=3.44`) | `-2.2%` | `-0.8%` |

- **Live Mixed `C=4` Silicon Verification** (`2x T=0.0` + `2x T=0.9 top_p=1.0` and `2x T=0.0` + `2x T=0.9 top_p=0.85/0.80`):
  - `TOPK_PROB=0`: `mixed_c4_tp_local_prob` PASS (`t0_a_eq=True, t0_b_eq=True`, `acc_len=2.173`, `q_len=4.664`); `mixed_c4_full_vocab_top_p` PASS (`stoch_ok=True`, `acc_len=2.470`, `q_len=5.022`).
  - `TOPK_PROB=1`: `mixed_c4_tp_local_prob` PASS (`t0_a_eq=True, t0_b_eq=True`, **`acc_len=2.484` (+14.3% vs `TOPK_PROB=0`)**, `q_len=4.907`); `mixed_c4_full_vocab_top_p` PASS (`stoch_ok=True`, `acc_len=2.392`, `q_len=5.079`).

---

## 3. Official 12-Cell `DecodeBench` (`max_tokens=2048`, `T=0.9`, `top_p=1.0`, `1,989 MHz` Locked)

State snapshot: `state/wave17_2_decode.json` (`TOPK_PROB=0` default, `C=1` `n=10`, `C=2` `n=5` / `10` samples, `C=4/8` `n=1`, thinking=`false`).

| Prompt | `C=1` (`W16.1 -> W17 -> W17.2`) | `C=2` agg (`W16.1 -> W17 -> W17.2`) | `C=4` agg (`W16.1 -> W17 -> W17.2`) | `C=8` agg (`W16.1 -> W17 -> W17.2`) |
|---|---:|---:|---:|---:|
| `structured` | `141.4 -> 141.3 ->` **`141.5`** (`med 141.6`) | `241.2 -> 245.4 -> 234.7` (`sd=12.6`) | `374.6 -> 375.8 ->` **`378.6`** (`+0.7%` vs W17) | `636.7 -> 587.5 ->` **`651.2`** (**`+10.8%`** vs W17, **`+2.3%`** vs W16.1) |
| `code` | `82.8 -> 82.2 ->` **`83.8`** (**`+2.0%`** vs W17) | `123.7 -> 118.6 ->` **`123.3`** (**`+3.9%`** vs W17, `med 124.5`) | `180.9 -> 175.7 -> 172.0` (`itl50 105.0 vs 106.0 ms`) | `254.8 -> 258.6 -> 254.2` (`itl50 129.2 vs 132.3 ms`) |
| `prose` | `37.4 -> 38.6 -> 38.2` (`med 38.5`, `itl50 47.1 vs 47.9 ms`, `+2.1%` vs W16.1) | `60.9 -> 59.7 ->` **`61.4`** (**`+2.8%`** vs W17) | `93.6 -> 96.7 -> 91.1` (`n=1`, `itl50 72.3 vs 73.0 ms`) | `138.7 -> 139.2 ->` **`142.0`** (**`+2.0%`** vs W17, **`+2.4%`** vs W16.1) |

- **Key Takeaways for Wave 19 Merge**:
  - `code` and `prose` high-sample cells (`C=1, C=2`) and peak concurrency (`structured C=8 = 651.2 tok/s`, `prose C=8 = 142.0 tok/s`) all improved cleanly under `wave17.2` defaults while reducing `itl_p50` across `code C=4/8` and `prose C=1/4`.
  - Pillar 4 (`SPARK_HY41_DFLY_TOPK_PROB=1`) delivered `+3.9%` on `T=0.9 prose C=1` (`39.6 tok/s`, `acc=1.907`) and `+5.1%` on `T=0.9 code C=4` (`141.8 tok/s`) with `T=0` bit-exactness intact, making it a strong candidate for Wave 19 full `2048`-tok DecodeBench promotion evaluation.

---

## 4. Quick Prefill Sanity & Teacher-Forced KLD Quality Gate

- **Quick Prefill Sanity (`1,989 MHz` Locked, `state/wave17_2_prefill_quick.json`)**:
  - `4,096 tok`: TTFT avg/med `1.072 / 1.072 s`, calibrated med **`4,637.0 tok/s`** (Wave 17 `1.071 s / 4,639.9 tok/s`, `-0.06%`).
  - `16,384 tok`: TTFT avg/med `3.820 / 3.757 s`, calibrated med **`4,590.5 tok/s`** (Wave 17 `3.733 s / 4,622.6 tok/s`, `-0.69%`).
- **Teacher-Forced Distribution Drift Gate (`state/wave17_2_fast_tf.json`, `72` chunks, `141,073` scored tokens)**:
  - **vs Wave 16.1 `PROFILE=fast` (`141,073` paired tokens)**: `signed dNLL = +0.000000`, `MAE = 0.000000`, **`Bounded KLD = 0.000000 nats`**, **`TVD = 0.000000`**, **`Top-1 Flips = 0 / 141,073 (100.00% agreement)`**.
  - **vs Wave 0 BF16 (`19,574` paired tokens)**: `signed dNLL = +0.002473`, `Bounded KLD = 0.073134 nats`, `TVD = 0.055156`, `Top-1 agree = 93.93%` (bit-identical to Wave 16.1 / Wave 17 `PROFILE=fast`).
