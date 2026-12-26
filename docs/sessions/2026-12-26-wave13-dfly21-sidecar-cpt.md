# Wave 13: `DFly2.1` Sidecar CPT Pipeline & Non-Destructive Override Hook (`2x DGX Spark TP=2`)

## Background & Root Cause

At `temperature=0.9, top_p=1.0`, `Hy4.1-flash` (`Xylolabs/Hy4.1-flash-NVFP4`) achieves strong speculative acceptance on low-entropy `structured` (`7.86 tok/step`, `143.1 tok/s`) and `code` (`4.61 tok/step`, `78.2 tok/s`), but drops to `1.56 tok/step` (`33.8 tok/s`) on `prose` and `1.63–2.02 tok/step` under `think=True` (`reasoning_effort="high"`):

1. Stock built-in `DFly2.1` (`91` BF16 tensors under `model.dfly_layers.*`, `0.85B` params) and its `confidence_head` (`[1, 3200]`) are poorly calibrated for flattened `T=0.9, top_p=1.0` prose and `<think>` distributions (slot-0 acceptance `~34.1%`).
2. Standard forward-KL distillation over-spreads draft probability mass into long tails (`top_p=1.0`), directly penalizing $\alpha_k = 1 - \operatorname{TV}(P_T, Q_T) = \sum_v \min(P_T(v), Q_T(v))$.

Wave 13 implements the proven **Tencent AngelSpec (`arXiv:2607.25852v1`) + DFly2 (`arXiv:2611.34776v1`) + `pierrelouisdelx` (`hb12_angelspec`)** sidecar Continual Pre-Training (CPT) recipe end-to-end for `2x DGX Spark (128 GiB UMA/node, 200GbE CX7 RoCE)` at `TP=2`, while leaving the `153.64 GiB` target checkpoint untouched on disk (`KL = 0` target distribution).

## 1. Non-Destructive `DFly2.1` Sidecar Override Hook

- **`patches/apply_hy41_hooks.py` (`patch_envs`, `patch_dfly`)**:
  - Registers `SPARK_HY41_DFLY_WEIGHTS_OVERRIDE` and `SPARK_HY41_DFLY_OVERRIDE_STRICT` (default `1`).
  - Inside `HYV4DFlyForCausalLM.load_weights`, `_apply_dfly_weights_override` runs **after** base checkpoint weights load and **before** `_quantize_dfly_linears_onload(self.model)` (`SPARK_HY41_DFLY_ONLOAD_FP8=1`) and MLA `process_weights_after_loading`:
    - Accepts canonical `model.dfly_layers.*`, `language_model.model.dfly_layers.*`, `dfly_layers.*`, and AngelSpec `layers.*` prefixes, supporting both full `91`-tensor Stage-2 sidecars and partial `16`-tensor Stage-1 head sidecars.
    - Routes stacked projections (`q_a_proj` + `kv_a_proj_with_mqa` -> `fused_qkv_a_proj`, `gate_proj` + `up_proj` -> `gate_up_proj`) and TP=2 sharded parameters (`q_b_proj`, `kv_b_proj`, `linear_gate`, `o_proj`, `down_proj`, `logit_correction.out_proj`, `learnable_sink_param`) through each parameter's native vLLM `weight_loader`, and refreshes `W_UK_T` / `W_UV` views when present.
- **`overlay/vllm/models/hy_v4_flash/nvidia/startup_accel.py`**:
  - Hashes `SPARK_HY41_DFLY_WEIGHTS_OVERRIDE` content (`dfly_override_sha256`) into `_compute_av_cache_file` so swapping or overwriting a fine-tuned sidecar automatically refreshes `AdaptiveVerification` cost curves.
- **`scripts/tp2.sh` & `.env.local.example`**:
  - Setting `DFLY_OVERRIDE_PATH=/path/to/dfly21_override.safetensors` verifies file presence on both `$HEAD` and `$WORKER`, mounts `-v "$DFLY_OVERRIDE_PATH:/models/hy41-dfly-override.safetensors:ro"`, and passes `SPARK_HY41_DFLY_WEIGHTS_OVERRIDE=/models/hy41-dfly-override.safetensors`.

## 2. Target-Aligned High-Think + Bilingual Prose + Code Rollout Collector

- **`tools/build_dfly21_prompts_8k.py` & `tools/rollout_dfly21_corpus.py`**:
  - `build_dfly21_prompts_8k.py` streams 7 ungated public HuggingFace datasets (`OpenThoughts-114k`, `Magpie-Pro-300K-Filtered`, `ultrachat_200k`, `Magicoder-OSS-Instruct-75K`, `hermes-function-calling-v1`, `evol-instruct-korean`, `KoAlpaca-v1.1a`) via Parquet CDN to build a globally deduplicated `8,000`-prompt manifest in the `35 : 25 : 20 : 20` ratio (`reasoning_math_swe` `2,800` [EN 75% / KO+CS 25%, High-think 85%], `en_prose` `2,000` [High-think 50%], `code_structured` `1,600` [EN 70% / KO->EN 30%, High-think 45%], `ko_prose` `1,600` [High-think 50%]), evenly interleaved so any pilot prefix (`600` rows) preserves the exact `35:25:20:20` mix.
  - `rollout_dfly21_corpus.py` defaults to `--max-tokens 4096`, `--num-prompts 8000`, `T=0.9, top_p=1.0`, and supports sealed LiteLLM (`--via-litellm`), direct OpenRouter (`--openrouter`, `provider.only=["Tencent"]`), and local `tp2.sh`.
  - Preserves `<think>...</think>` spans and exact token IDs (`return_token_ids=True` with `/tokenize` and `AutoTokenizer` fallbacks), plus `--from-own-corpus docs/hy41_own_answers_corpus.json` offline conversion.

## 3. `2x DGX Spark TP=2` `DFly2.1` CPT Engine & Turnkey Launcher

- **`tools/train_dfly21_cpt.py` & `scripts/train_dfly21_tp2.sh`**:
  - **`HeadwiseMuonAdamW`**: FP32 master weights, global TP-aware grad clip (`0.5`), 5-step quintic Newton-Schulz `(3.4445, -4.7750, 2.0315)` with head-wise orthogonalization on `q_b_proj` (`[H_loc, 256, 1024]`), `linear_gate` (`[H_loc, 256, 3072]`), and `kv_b_proj` (`W_UK` `[H_loc, 192, 512]` + `W_UV` `[H_loc, 256, 512]`), TP-AllGathered Newton-Schulz on `o_proj`/`gate_proj`/`up_proj`/`down_proj`, and `AdamW` on 1-D norms/gates, `logit_correction.out_proj`, and `confidence_head`.
  - **Zero-Full-Vocab-AllGather TP=2 Acceptance Objective (`T = 0.9`)**:
    - Top-$K$ (`K = 10,000`) `lk_hybrid` (`eta = 3.0`) with `(K + 1)`-th residual tail-mass bucket ($\sum p = \sum q = 1$).
    - `reach_worth` (`D-PACE`, $\rho = 0.5$) detached survival row weighting.
    - `e2e_tv = 0.5` vocab-chunked (`8192`) exact full-vocab multi-step survival objective $1 - \frac{1}{|\mathcal{I}| D}\sum_i \sum_{m=0}^{D-1} \prod_{r=0}^m \alpha_{i,r}$.
    - `L_conf` (`0.1`) BCE calibration of `confidence_head` (`[1, 3200]`) against detached $T=0.9$ overlap acceptance $\alpha_{i,k}$.
  - **End-to-End Cluster Workflow**:
    ```bash
    # Option 1A (Recommended, ~20 min, ~$0.45 for 2,400 rollouts): OpenRouter Tencent upstream via sealed LiteLLM
    ./scripts/train_dfly21_tp2.sh rollout --via-litellm http://192.168.0.122:4000
    # Option 1B: Direct OpenRouter API key (strictly pinned to provider.only=["Tencent"])
    OPENROUTER_API_KEY=sk-or-... ./scripts/train_dfly21_tp2.sh rollout --openrouter
    # Option 1C: Local tp2.sh server rollout
    ./scripts/train_dfly21_tp2.sh rollout

    ./scripts/train_dfly21_tp2.sh train     # 2) run TP=2 CPT on HEAD+WORKER & sync consolidated BF16 sidecar
    ./scripts/train_dfly21_tp2.sh serve     # 3) relaunch tp2.sh with DFLY_OVERRIDE_PATH mounted :ro
    ```

## 4. CPT v3 Retraining (`3.33M` Tokens), `confidence_head` Calibration & Y-Tree `k=1` Fix (2026-12-27)

- **Corpus & Disjoint Holdout (`val80`)**:
  - Merged `1,151` deduplicated `Hy4.1-flash` (`T=0.9, top_p=1.0`) trajectories (`3,332,815` response tokens: `330 reasoning_math_swe`, `312 ko_prose`, `302 en_prose`, `207 code_structured`; `803 high / 348 no_think`) with `0` prompt overlap against `val80_rollouts.jsonl` (`80` trajectories, `221,579` response tokens, `1,920` fixed blocks = `13,440` draft slots).
- **Serving-Greedy Marginal Forward KL (`--objective serving-greedy`, `T_kl=1.0, rev_kl=0.0, topk=1024`)**:
  - Because `DFly2.1` drafts `[x_a, MASK, ..., MASK]` in parallel without observing intermediate draft tokens $x_{a+1..a+k-1}$, pure `T_kl=1.0` Forward KL recovers the exact arithmetic marginal posterior $\mathbb{E}[P_T(\cdot \mid x_{\le a+k})]$ that maximizes greedy draft acceptance on Slots `1..6`, whereas Reverse KL collapses onto geometric-mean zero-avoidance.
  - Across `240` scale-aware `AdamW` steps (`lr=3.0e-6 -> 5.0e-7` trunk, `2.5x` heads, `0.25x` 1-D norms, `0.05x` `gate1`/`gate2`), unseen `val80` climbed monotonically: `serve_E[tok/step]` `3.5748 -> 3.5945 (+0.0197)`, `p0` `72.46% -> 73.66% (+1.20%p)`, `ytree_p0` `82.09% -> 82.87% (+0.78%p)`, `ko_prose p0` `68.9% -> 72.4% (+3.5%p)`, `en_prose p0` `65.0% -> 66.9% (+1.9%p)`.
- **Two Critical Live-Serving Discoveries & Fixes**:
  1. **`--freeze-confidence-head` Default (`train_dfly21_cpt.py`, `train_dfly21_tp2.sh`)**: `PROFILE=fast` `AdaptiveVerification` (`SPARK_HY41_AV_VERIFY_COST_SCALE=2.6`, `MIN_SURVIVAL=0.08`) is calibrated to Stock `DFly2.1`'s `T=0` `confidence_head` (`~0.75`). Training `confidence_head` against `T=0.9` `serve_p1` shifted `confidence_head.proj.bias` by `150.8%` and truncated `61.3%` of steps to `k=1` (`q_len=2`). Keeping `confidence_head` frozen at Stock `T=0` weights (while still exporting all `91` tensors for `SPARK_HY41_DFLY_OVERRIDE_STRICT=1`, `sha256=fb19acd9db6601ec...`) restores optimal draft-depth selection.
  2. **`ytree_hy41.py` `k=1` (`q_len=2`) Slot-0 Drop Bug (`overlay/vllm/models/hy_v4_flash/nvidia/ytree_hy41.py:406`)**: `_prepare_ytree_hy41_batch_kernel` gated `is_pure_decode` on `q_len >= 3` instead of `q_len >= 2` (needed only for `use_tree`), setting `p_tok = -1` and forcing `0%` Slot-0 acceptance on every step where `AdaptiveVerification` chose `num_drafts = 1` (`23.6%` of steps even on Stock!). Relaxing `is_pure_decode` to `q_len >= 2` while keeping `(q_len >= 3)` inside `use_tree` lifts live Slot-0 `acc/ver` from `48.61%` (Stock) -> `55.91%` (Sidecar) -> `60.42%` (Sidecar + `ytree` fix) and `mean_acc_len` from `2.2830 -> 2.4172 -> 2.4597` (`+7.74%`).
- **Live TP=2 `PROFILE=fast` DecodeBench (`C=1`, `T=0.9, top_p=1.0`, `max_tokens=2048`, `n=4` per cell, `avg / med tok/s`)**:
  - `prose` (`thinking=False`): `34.12 / 34.14` (Stock) -> `36.99 / 36.95` (Sidecar, `+8.4%`) -> **`38.57 / 38.53`** (Sidecar + `ytree`, **`+13.0% / +12.9%`**)
  - `prose` (`thinking=True`): `34.87 / 34.83` (Stock) -> `35.77 / 36.08` (Sidecar, `+2.6% / +3.6%`) -> **`38.05 / 38.07`** (Sidecar + `ytree`, **`+9.1% / +9.3%`**)
  - `code` (`thinking=False`): `78.10 / 78.31` (Stock) -> `83.51 / 82.05` (Sidecar, `+6.9% / +4.8%`) -> **`84.39 / 85.27`** (Sidecar + `ytree`, **`+8.1% / +8.9%`**)
  - `structured` (`thinking=True`): `75.50 / 72.18` (Stock) -> `76.75 / 75.87` (Sidecar, `+1.7% / +5.1%`) -> **`80.02 / 80.73`** (Sidecar + `ytree`, **`+6.0% / +11.8%`**)
  - `structured` (`thinking=False`): `140.24 / 140.28` (Stock) -> `140.73 / 140.55` (Sidecar) -> `139.68 / 139.68` (Sidecar + `ytree`, parity within `0.5 sd`)
  - `code` (`thinking=True`): `44.01 / 44.49` (`sd=3.35`, Stock) -> `43.31 / 43.10` (`sd=1.33`, Sidecar) -> `42.27 / 42.80` (`sd=1.9`, Sidecar + `ytree`, within `0.5 sd` of Stock `<think>` length variance)
