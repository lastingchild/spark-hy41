# Lossless Standard & Active NLL / KLD Baseline Protocol (`spark-hy41`)

All engine, kernel, communication, and speculative-decoding optimizations in `spark-hy41` are governed by a **2-Stage Active Baseline Protocol (Tier 2 + Tier 3)** with a clean three-tier profile taxonomy (`fp8_per_channel` ON by default for all serving profiles):

- **`PROFILE=reference`**: Raw unquantized-BF16 checkpoint baseline (`W4A16_NVFP4` Marlin MoE, unquantized `BF16` dense linears, `FP32` router, unquantized `BF16->FP32` `lm_head`; audit-only baseline used to freeze `docs/nll_reference.json` and `state/wave0_lossless_tf.json`, never used for serving).
- **`PROFILE=lossless`**: Official-spec `KL=0` serving profile — **`fp8_per_channel` ON** (`334` target + `35` DFly PTPC FP8 linears, matching Tencent's official `Hy4.1-flash-INT4` serving recipe and official `Tencent` `quant="fp8"` API while replacing `INT4` Routed MoE with `NVFP4`) + **`W4A16` Humming MoE** + **unquantized `BF16 -> FP32` target `lm_head`** (`SPARK_HY41_TARGET_LM_HEAD_FP8=0`) + **`KL=0` speculative decoding** (`1x`-weight Sparse Top-8 draft + `64 B/row` TP-local `0-KLD` sparse residual verifier + `1`-Split Y-Tree + `CopyDrafter(31)`).
- **`PROFILE=fast`** (default): Production SM121 ceiling serving profile (`fp8_per_channel` ON + `W4A16` Humming MoE + `KL=0` speculative decoding, allowing opt-in `SPARK_HY41_TARGET_LM_HEAD_FP8=1` direct `FP8 -> FP32` target `lm_head` when validated).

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
| **Tier 3: Local Engine / Kernel Tuning Gate** | Proving `spark-hy41` serving optimizations (`fp8_per_channel` PTPC FP8, `SparkNet` DirectMesh, CUDA graphs, `DFly2.1` on-load PTPC FP8, `W4A16` Humming MoE + `BF16` router, SM121 ops, `KL=0` spec decode, GLP co-serving) stay within strict NLL/KLD bounds vs frozen `PROFILE=reference` (`--enforce-eager NO_SPEC=1`) | `tools/quality_gate.py` (`fidelity`, `tf-collect`, `tf-compare`, `collect`, `compare`), `tools/verify_c4_m64.py`, `tools/stress_mixed_coserving.py`, `tools/check_spills.py` | **`PROFILE=reference`**:<br>- `overall |dNLL| <= 0.0005` vs `xylolabs_nvfp4_w4a16_eager`<br>- `verify_c4_m64` `worst_max_dlp = 0.000000`<br>**`PROFILE=lossless` / `PROFILE=fast` (`fp8_per_channel` ON)**:<br>- `fidelity` `max |dNLL| <= 0.035` vs `PROFILE=reference`<br>- `tf-compare` `Bounded KLD <= 0.066 nats`<br>- `KL = 0.000000` speculative verification + `0 B` spills |

---

## 3. Day-1 Bring-Up & Tuning Execution Sequence

Run all benchmarks and gates at the locked GB10 production baseline (`GPU 2,000 MHz` / `CPU 3,000 MHz` on `spark-f124` and `spark-ab5b`):

1. **Freeze Day-1 Eager Reference on Official Own-Answer Corpus (`PROFILE=reference`, `NO_SPEC=1`, `--enforce-eager`)**:
   ```bash
   python3 tools/quality_gate.py fidelity --url http://192.168.0.107:8100 \
     --record-reference xylolabs_nvfp4_w4a16_eager --save-tokens state/eager_w4a16_nll.json
   python3 tools/quality_gate.py tf-collect --url http://192.168.0.107:8100 \
     --include-long --out state/wave0_lossless_tf.json
   ```
2. **Verify `PROFILE=lossless` (`fp8_per_channel` ON + `W4A16` MoE + `BF16` `lm_head` + `KL=0` Speculative Decoding)**:
   ```bash
   python3 tools/quality_gate.py fidelity --url http://192.168.0.107:8100 \
     --reference-key xylolabs_nvfp4_w4a16_eager --max-dnll 0.035 \
     --save-tokens state/lossless_fp8_ptpc_nll.json
   python3 tools/quality_gate.py tf-collect --url http://192.168.0.107:8100 \
     --out state/lossless_fp8_ptpc_tf.json
   python3 tools/quality_gate.py tf-compare state/wave0_lossless_tf.json \
     state/lossless_fp8_ptpc_tf.json --out state/lossless_fp8_ptpc_tf_compare.json
   python3 tools/openrouter_reference.py compare-greedy --url http://192.168.0.107:8100
   python3 tools/check_spills.py /root/.cache/tilelang --docker hy41-tp2 --max-spills 0
   ```
3. **Compare `PROFILE=fast` (Optional `SPARK_HY41_TARGET_LM_HEAD_FP8=1` Direct FP8->FP32 Target `lm_head`) Against `PROFILE=lossless`**:
   ```bash
   python3 tools/quality_gate.py tf-collect --url http://192.168.0.107:8100 \
     --out state/fast_fp8_lmhead_tf.json
   python3 tools/quality_gate.py tf-compare state/wave0_lossless_tf.json \
     state/fast_fp8_lmhead_tf.json --out state/fast_fp8_lmhead_tf_compare.json
   ```
