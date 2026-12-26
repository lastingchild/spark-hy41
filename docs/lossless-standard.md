# Lossless Standard & Active NLL / KLD Baseline Protocol (`spark-hy41`)

All engine, kernel, communication, and speculative-decoding optimizations in `spark-hy41` are governed by a **2-Stage Active Baseline Protocol (Tier 2 + Tier 3)** across **two serving profiles** (`fp8_per_channel` ON by default in both):

- **`PROFILE=reference`**: Official `Hy4.1-flash-INT4`-spec lossless serving: **`fp8_per_channel` ON** (`334` target + `4` `FlashEngram` + full `DFly2.1` on-load PTPC FP8 linears + `draft.lm_head`, zero-copy `W8A8` prefill on `M >= 129`) + **`W4A16` Humming decode / `W4A8` Direct-Humming prefill MoE (`SPARK_HY41_PREFILL_MOE_MODE=w4a8`)** + **`BF16 -> FP32` target `lm_head` pinned** (`SPARK_HY41_TARGET_LM_HEAD_FP8=0`) + **`KL=0` speculative decoding** (`1x`-weight Sparse Top-8 draft + `64 B/row` TP-local `0-KLD` sparse residual verifier + `1`-Split Y-Tree + `CopyDrafter(31)`). Verified on `19,574` tokens at **`Bounded KLD = 0.057393 nats <= 0.066`**.
- **`PROFILE=fast`** (default): **`fp8_per_channel` ON** + **full `DFly2.1` PTPC FP8** + **`W4A16` Humming decode / `W4A4` Direct-Humming prefill MoE (`SPARK_HY41_PREFILL_MOE_MODE=w4a4`)** + **validated shared `FP8 -> FP32` target `lm_head` (`SPARK_HY41_TARGET_LM_HEAD_FP8=1`)** + **`KL=0` speculative decoding**.

*(Note: Tier-1 local 410 GiB BF16 layer-streaming via `tools/bf16_layer_oracle.py` is archived as optional and not required for active operations.)*

---

## 1. OpenRouter Official Endpoint Constraints

Live endpoint verification (`python3 tools/openrouter_reference.py probe`) against `https://openrouter.ai/api/v1/models/tencent/hy4.1-flash/endpoints` established:

1. `tencent/hy4.1-flash` (`1,048,576` context) is served by **`Tencent` (`quant="fp8"`, `$0.0350/1M` in, `$0.1405/1M` out)** and **`DeepInfra` (`quant="fp4"`)**.
2. Neither upstream exposes `logprobs`, `top_logprobs`, or `/v1/completions` `echo=true` prompt logprobs.

Therefore, we pin `provider.only=["Tencent"], allow_fallbacks=False` via LiteLLM's sealed `openrouter` DB credential to harvest **80 official `T=0` own-answer trajectories** (`40` diverse prompts x `no_think` + `think`), and perform all exact Teacher-Forced `NLL` and `top-20` `Bounded KLD` / `TVD` / `JSD` measurements locally on `spark-hy41`.

---

## 2. Active Baseline Architecture (Tier 2 + Tier 3)

| Stage | Baseline Question Answered | Tooling & Artifacts | Quantitative Metrics & Gates |
| :--- | :--- | :--- | :--- |
| **Tier 2: Official `Tencent` Own-Answer Corpus & Greedy Parity** | Authentic official `Hy4.1-flash` deployment distribution (`40` prompts x `no_think` + `think` = `80` rollouts across Korean tax/accounting, systems, code, math, structured JSON/YAML, and 2K-3K multi-clause audits) + `T=0` trajectory agreement | `tools/openrouter_reference.py` -> `docs/openrouter_t0_rollouts.json` & `docs/hy41_own_answers_corpus.json` | 1. Feeds `docs/hy41_own_answers_corpus.json` into `quality_gate.py` so local NLL & KLD are scored on official `Hy4.1-flash`'s **own answers**.<br>2. `compare-greedy` measures `T=0` exact match, prefix agreement, and edit similarity between local `spark-hy41` and official `Tencent`. |
| **Tier 3: Local Engine / Kernel Tuning Gate** | Proving `spark-hy41` serving optimizations (`fp8_per_channel` PTPC FP8, `SparkNet` DirectMesh, CUDA graphs, `DFly2.1` on-load PTPC FP8, `W4A16` Humming MoE + `BF16` router, SM121 ops, `KL=0` spec decode, GLP co-serving) stay within strict NLL/KLD bounds | `tools/quality_gate.py` (`fidelity`, `tf-collect`, `tf-compare`, `collect`, `compare`), `tools/stress_mixed_coserving.py`, `tools/check_spills.py` | **`PROFILE=reference` & `PROFILE=fast` (`fp8_per_channel` ON)**:<br>- `fidelity` `max |dNLL| <= 0.035` vs frozen checkpoint baseline<br>- `tf-compare` `Bounded KLD <= 0.066 nats`<br>- `KL = 0.000000` speculative verification + `0 B` spills |

---

## 3. Day-1 Bring-Up & Tuning Execution Sequence

Run all benchmarks and gates at the locked GB10 production baseline (`GPU 2,000 MHz` / `CPU 3,000 MHz` on `spark-f124` and `spark-ab5b`):

1. **Verify `PROFILE=reference` (`fp8_per_channel` ON + `W4A16` MoE + `BF16 -> FP32` Target `lm_head` Pinned + `KL=0` Speculative Decoding)**:
   ```bash
   PROFILE=reference ./scripts/tp2.sh up
   python3 tools/quality_gate.py fidelity --url http://192.168.0.107:8100 \
     --reference-key xylolabs_nvfp4_w4a16_eager --max-dnll 0.035 \
     --save-tokens state/reference_fp8_ptpc_nll.json
   python3 tools/quality_gate.py tf-collect --url http://192.168.0.107:8100 \
     --out state/reference_fp8_ptpc_tf.json
   python3 tools/quality_gate.py tf-compare state/wave0_lossless_tf.json \
     state/reference_fp8_ptpc_tf.json --out state/reference_fp8_ptpc_tf_compare.json
   python3 tools/openrouter_reference.py compare-greedy --url http://192.168.0.107:8100
   python3 tools/check_spills.py /root/.cache/tilelang --docker hy41-tp2 --max-spills 0
   ```
2. **Compare `PROFILE=fast` (Default Serving; Optional `SPARK_HY41_TARGET_LM_HEAD_FP8=1` Direct FP8->FP32 Target `lm_head`) Against `PROFILE=reference`**:
   ```bash
   PROFILE=fast ./scripts/tp2.sh up
   python3 tools/quality_gate.py tf-collect --url http://192.168.0.107:8100 \
     --out state/fast_tf.json
   python3 tools/quality_gate.py tf-compare state/reference_fp8_ptpc_tf.json \
     state/fast_tf.json --out state/fast_vs_reference_tf_compare.json
   ```
