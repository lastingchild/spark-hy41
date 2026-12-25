# spark-hy41

Standalone vLLM + TileLang + GLP v1-v4 runtime for serving **Tencent `Hy4.1-flash`** (`Xylolabs/Hy4.1-flash-NVFP4`, NVFP4 routed LatentMoE + per-row FP8 Engram + BF16 attention/ViT + on-load PTPC FP8 `DFly2.1`) at **TP2** on two **NVIDIA DGX Spark (GB10, SM121 / ARM64)** nodes connected over direct 200GbE ConnectX-7 RoCE.

Modeled after `spark-ernie55`, built on top of the public ARM64 `vllm/vllm-openai:hy41-flash` base image (`sha256:bb5faa640fc35eaa108c1bf49c93d78a22e5274ff71e926c8e10bf93a9fac0a1`) upgraded in Stage 1 to **CUDA 13.5.37 SBSA + cuBLAS 13.10.0.20**.

## Architecture & Pre-Wired GB10 SM121 Tunings

- **Base Model**: `HYV4FlashForConditionalGeneration` — `42` layers (`1` Dense + `41` LatentMoE `E=512, top-16, H=3072, K_lat=1536, I_moe=1536`, `swiglu_limit=10.0`), `4`-stream **iHC** (`comb = I_4`), `30` SWA MLA (`64h, win=512`) + `12` Sparse MLA (`32h, top-2048`) + `12` `IndexPool` (`ratio=4, 16h x 128d`), `4` `FlashEngram` tables (`0-based L1,11,21,31`, `60.24 GiB` FP8 -> `30.12 GiB/rank`), `27`-layer SigLIP2 ViT (`0.43B`), and `5`-layer `DFly2.1` block drafter (`block_size=8, k=7`, KV + Index Share on `L25,29,33,37,41`).
- **Two Serving Profiles (`scripts/tp2.sh`)**:
  - `PROFILE=lossless` (default): `W4A16_NVFP4` Marlin FP4xBF16 MoE (`KL = 0.0179`, `2.36x` lower KL than W4A4), FP32 router GEMM, and on-load PTPC FP8 `DFly2.1` (`0-ULP` target distribution).
  - `PROFILE=fast`: `W4A4` NVFP4 MoE (`289 TFLOP/s` prefill), `SPARK_HY41_BF16_ROUTER_GEMM=1` (cuBLAS BF16->FP32 Tensor Core router, eliminating the `146 ms @ 16K` SM121 SIMT SGEMM cliff), and on-load PTPC FP8 `DFly2.1`.
- **SparkNet v0.9.4 + GB10 CPU Core Isolation**: One-shot DirectMesh RoCE (`<=2 MiB`, `SPARKNET_MULTI_CTA=0`) + 1-hop commutative PyNCCL RDMA (`>2 MiB` prefill) with dedicated GB10 Cortex-X925 pinning (`CPU 19` `sparknet-proxy`, `CPU 18` `VLLM::Worker_TP*`, `CPU 9` `sparknet-mesh`, `CPUs 5..8` `worker_aux`, `CPU 17` `EngineCore`).
- **GB10 UMA Protections**: Host-heap `malloc_trim(0)` + `c10::mi_collect` reclaim, `SPARK_HY41_PF_DISCARD_L2=1` (`24 MiB` `discard.global.L2` dead-scratch clamp), fixed-128 padded `prompt_logprob` chunking (`~62 MiB`), and dual-phase `memguard`.
- **Lossless GLP v1-v4 Co-Serving**: Zero-spill `H=3072` (`threads=384, vec=8, chunks=1, span=8`) TileLang `iHC` projection + `HYV4FlashModelState` (`DeepseekV41ModelState` subclass preserving `lookback_token_ids` and SWA replay) + MLA KV / `IndexPoolCache` block-hash isolation.

## Quickstart

```bash
cp .env.local.example .env.local   # fill in HEAD, WORKER, MASTER, MODEL
./scripts/build.sh spark-f124 --sync-to spark-ab5b
PROFILE=lossless ./scripts/tp2.sh up
./scripts/tp2.sh status
```

## Verification & Active NLL / KLD Baseline Suite (Tier 2 + Tier 3)

- [docs/lossless-standard.md](docs/lossless-standard.md) — Active 2-stage baseline protocol:
  - **Tier 2 (`tools/openrouter_reference.py`)**: Official `Tencent` (`tencent/hy4.1-flash`) `T=0` 80-rollout (`40` prompts x `no_think` + `think`) own-answer corpus (`docs/hy41_own_answers_corpus.json`) + greedy trajectory comparator (`docs/openrouter_t0_rollouts.json`).
  - **Tier 3 (`tools/quality_gate.py`, `tools/verify_c4_m64.py`, `tools/stress_mixed_coserving.py`, `tools/check_spills.py`)**: Local Day-1 frozen `--enforce-eager NO_SPEC=1` NLL/KLD baseline (`|dNLL| <= 0.0005`, `M <= 64 max_dlp = 0.000000`, Stock `0-ULP` GLP co-serving, `0 B` spills).
- [docs/kernel-map.md](docs/kernel-map.md) — GB10 SM121 subsystem & kernel map.
- [docs/rejected.md](docs/rejected.md) — Pre-audited traps and rejected configurations.
- [docs/model.md](docs/model.md) & [docs/ideal-ceiling.md](docs/ideal-ceiling.md) — Architecture facts and roofline ceilings.
