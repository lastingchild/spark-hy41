# Lossless Standard & Active NLL / KLD Baseline Protocol (`spark-hy41`)

All engine, kernel, communication, and speculative-decoding optimizations in `spark-hy41` are governed by a **2-Stage Active Baseline Protocol (Tier 2 + Tier 3)** separating **checkpoint/provider trajectory parity** from **local engine/kernel drift** (`0-ULP` lossless vs `PROFILE=fast`).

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
| **Tier 3: Local Engine / Kernel Tuning Gate** | Proving `spark-hy41` runtime optimizations (`SparkNet` DirectMesh, CUDA graphs, `DFly2.1` on-load PTPC FP8, `W4A16` vs `W4A4` + `BF16` router, SM121 ops, GLP co-serving) introduce zero unintended drift vs Day-1 `--enforce-eager NO_SPEC=1` | `tools/quality_gate.py` (`fidelity`, `tf-collect`, `tf-compare`, `collect`, `compare`), `tools/verify_c4_m64.py`, `tools/stress_mixed_coserving.py`, `tools/check_spills.py` | **`PROFILE=lossless`**:<br>- `overall |dNLL| <= 0.0005` vs `xylolabs_nvfp4_w4a16_eager`<br>- `tf-compare` `Bounded KLD p50 = 0.000000`, `TVD <= 0.15%`<br>- `verify_c4_m64` `worst_max_dlp = 0.000000`<br>- `stress_mixed_coserving` Stock `0-ULP` + `0 B` spills |

---

## 3. Day-1 Bring-Up & Tuning Execution Sequence

Run all benchmarks and gates with unlocked GPU/CPU clocks (`nvidia-smi -rgc` and `performance` CPU governor on `spark-f124` and `spark-ab5b`):

1. **Freeze Day-1 Eager Reference on Official Own-Answer Corpus (`PROFILE=lossless`, `NO_SPEC=1`, `--enforce-eager`)**:
   ```bash
   python3 tools/quality_gate.py fidelity --url http://192.168.0.107:8100 \
     --record-reference xylolabs_nvfp4_w4a16_eager --save-tokens state/eager_w4a16_nll.json
   python3 tools/quality_gate.py tf-collect --url http://192.168.0.107:8100 \
     --include-long --out state/eager_w4a16_tf.json
   ```
2. **Verify `PROFILE=lossless` Full Stack (CUDA Graphs + `SparkNet` + `DFly2.1` On-Load PTPC FP8)**:
   ```bash
   python3 tools/quality_gate.py fidelity --url http://192.168.0.107:8100 \
     --reference-key xylolabs_nvfp4_w4a16_eager --compare-tokens state/eager_w4a16_nll.json
   python3 tools/quality_gate.py --tf-compare state/eager_w4a16_tf.json \
     --url http://192.168.0.107:8100 --include-long --out state/lossless_spec_tf.json
   python3 tools/openrouter_reference.py compare-greedy --url http://192.168.0.107:8100
   python3 tools/verify_c4_m64.py --url http://192.168.0.107:8100
   python3 tools/stress_mixed_coserving.py --url http://192.168.0.107:8100
   python3 tools/check_spills.py /root/.cache/tilelang --docker hy41-tp2 --max-spills 0
   ```
3. **Quantify `PROFILE=fast` (`W4A4` MoE + `BF16` Tensor Core Router) Trade-Off Against `PROFILE=lossless`**:
   ```bash
   python3 tools/quality_gate.py fidelity --url http://192.168.0.107:8100 \
     --reference-key xylolabs_nvfp4_w4a16_eager --max-dnll 0.030 \
     --compare-tokens state/eager_w4a16_nll.json --save-tokens state/fast_w4a4_nll.json
   python3 tools/quality_gate.py --tf-compare state/eager_w4a16_tf.json \
     --url http://192.168.0.107:8100 --include-long --out state/fast_w4a4_tf.json
   ```
