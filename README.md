# spark-hy41

Standalone vLLM + TileLang + GLP v1-v4 runtime for serving **Tencent `Hy4.1-flash`** (`Xylolabs/Hy4.1-flash-NVFP4`, NVFP4 routed LatentMoE + per-row FP8 Engram + PTPC FP8 attention/FFN/`DFly2.1` + BF16 sensitivity-pinned layers) at **TP2** on two **NVIDIA DGX Spark (GB10, SM121a / ARM64)** nodes connected over direct 200GbE ConnectX-7 RoCE.

Modeled after `spark-ernie55`, built on top of the public ARM64 `vllm/vllm-openai:hy41-flash` base image (`sha256:bb5faa640fc35eaa108c1bf49c93d78a22e5274ff71e926c8e10bf93a9fac0a1`) upgraded in Stage 1 to **CUDA 13.5.37 SBSA + cuBLAS 13.10.0.20**.

## Target Precision Standard & Serving Profile Matrix (`PROFILE=reference` vs `PROFILE=fast`)

- **Target Implementation Level of `PROFILE=reference`**:
  `PROFILE=reference` targets exact precision-budget equivalence with Tencent's official HuggingFace **`tencent/Hy4.1-flash-INT4` checkpoint with vLLM's `fp8` option enabled (`INT4 + fp8 option ON` = `fp8_per_channel` Dense/MLA/Engram/DFly2.1 + per-row `FP8` `63.5B` Engram N-gram tables + `fp8_ds_mla` KV cache)**, fitting comfortably inside `2x 128 GB` GB10 UMA with `21.0 GiB/rank` KV pool (`1.81M+` tokens) while holding Tier-3 `19,574`-token Teacher-Forced **`Bounded KLD <= 0.066` nats** (`0.055923` nats measured vs Wave 0 BF16) and `KL = 0.000000` speculative decoding.
- **`PROFILE=fast` (Default Production Profile)**:
  Shares the exact same `fp8_per_channel` + `Engram FP8` + `fp8_ds_mla` + `KL = 0.000000` foundation as `PROFILE=reference`, while switching `M >= 129` prefill Routed MoE from `W4A8` (`195.5 TFLOP/s`) to **`W4A4` NVFP4 Tensor Cores (`391.1 TFLOP/s`)** and sharing the validated **`FP8 -> FP32` target `lm_head`** (`SPARK_HY41_TARGET_LM_HEAD_FP8=1`, `-177 MiB/rank` UMA).

| Module / Subsystem | Location & Scale | `Hy4.1-flash` (Base) | `Hy4.1-flash-INT4` (Official HF) | `PROFILE=reference` (`INT4 + fp8 option ON`) | `PROFILE=fast` (Default) | `spark-hy41` SM121 Kernel Implementation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MoE Routed Experts** | `L1..L41` (`512` exp/L, Top-16, `~71.3 GiB`) | `BF16` | `W4A8 INT4` (`group_size=128`) | Decode: `W4A16` / Prefill: **`W4A8`** (`w4a8`) | Decode: `W4A16` / Prefill: **`W4A4`** (`w4a4`) | `HummingIndexedExperts` (`M<=64`) + Direct-Humming `1`-barrier `BN=128` `m16n8k32`/`m16n8k64` (`M>=129`); opt-in Block-32 FP8 `W2` buffer (`SPARK_HY41_MOE_W2_BUF_FP8`) |
| **Attention Projections (MLA)** | `L0..L41` (`30L` SWA `64h` + `12L` Sparse `32h`) | `BF16` | `FP8` | **`fp8_per_channel`** (`W8A16` decode / **`W8A8` prefill**) | **`fp8_per_channel`** (`W8A16` decode / **`W8A8` prefill**) | Zero-hole `256 MiB` slabs: `SUBCHUNK_M=1024` Cutlass `W8A8` + fused `beta=1` residual `SWA o_proj` + `W8A16` `W_UK`/`W_UV` (`WIN_M=8448`, opt-in Wave 18.4 SMEM `W8A8` & `12L` slab-merged `Indexer` `W8A8`) |
| **MLA KV Cache** | `L0..L41` (`512` latent + `64` RoPE) | `BF16` | `fp8_ds_mla` (`FP8` + `BF16` `k_pe`) | **`fp8_ds_mla`** (`656 B/tok`) | **`fp8_ds_mla`** (`656 B/tok`) | Wave 18.4 register-direct PTPC FP8 `fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41` (`q_bf16_out=None`) + `<=576`-row SWA FP8 halo (`-49.6%` wire) + `912 B/row` Sparse gather |
| **Logit Correction** | `DFly2.1` `7`-slot rank-`128` head | `BF16` | `W4A8 INT4` | On-load **PTPC FP8** (CPT v3 sidecar compatible) | On-load **PTPC FP8** (CPT v3 sidecar compatible) | Fused SM121 Tensor-Core `dfly_lc_dual_rmsnorm_cat_bf16` + `dfly_out_proj_add_top2/top8_ptpc_bf16` (`KL = 0.000000` target verification) |
| **`DFly2.1` Drafter & Private `lm_head`** | `5` Dense MLA layers (`0.85B`, `k=7`) | `BF16` | `Block-FP8` | On-load **per-channel PTPC FP8** (`34` Dense + `5` `W_UK/W_UV` + `draft.lm_head`) | On-load **per-channel PTPC FP8** (`34` Dense + `5` `W_UK/W_UV` + `draft.lm_head`) | Higher KLD fidelity & decode throughput than `UE8M0` `Block-FP8`; `1 <= C <= 4` Multi-Request `1-Split Y-Tree` + `CopyDrafter(31)` |
| **Engram N-gram Tables & `proj`** | `L1, 11, 21, 31` (`63.5B` params) | `BF16` | `BF16` (`118.2 GiB`) | **Per-row `FP8` tables** (`60.24 GiB`) + **`fp8_per_channel` `proj`** (`W8A8` prefill) | **Per-row `FP8` tables** (`60.24 GiB`) + **`fp8_per_channel` `proj`** (`W8A8` prefill) | Cross-layer aux-stream table prefetch (`O5a`) + split-gather async P2P (`O5b`) + zero-`cat` `per_token_fp8_quant_cat2_bf16_hy41` (`Z4`) |
| **Dense FFN / Shared Experts / `LatentDown` & `LatentUp`** | `L0` Dense MLP + `L1..L41` Shared & Latent (`1536 <-> 3072`) | `BF16` | `BF16` (unquantized on disk) | **`fp8_per_channel`** (`W8A16` decode / **`W8A8` prefill**) | **`fp8_per_channel`** (`W8A16` decode / **`W8A8` prefill**) | `L0` `M/2` SP (`84/84` `100%` SP), `O3-AG/RS` RoCE overlap, `Z3` RS-hidden `LatentUp` `addmm_` (opt-in Wave 18.4 fused `RS_finish` -> PTPC FP8 `linear_w8a8_ptpc_res_bf16_hy41`), and fused `beta=1` residual `linear_w8a8_ptpc_res_bf16_hy41` across `41x shared_experts.down1` & `L0.down1` |
| **Sensitivity-Pinned Layers (ViT / Router / Target `lm_head` / `iHC`)** | `27L` SigLIP2 ViT (`0.43B`), `41L` `gate` (`3072->512`), `85x` `iHC`/Norm, `lm_head` | `BF16` / `FP32` | `BF16` / `FP32` (unquantized) | ViT `BF16`, Router `BF16->FP32`, `iHC`/Norm `FP32`, Sparse `Indexer` `head_weight`/`key_proj` `BF16`, **Target `lm_head` `BF16->FP32` pinned** | Same sensitivity pins, with validated **shared `FP8->FP32` Target `lm_head`** (`linear_w8a16_ptpc_f32`) | Preserves expert Top-16 routing stability, multimodal precision, and hyper-connection residual accumulation |


## Wave 18 Phase 4 — Zero-Quant-Launch SM121 Prefill Rearchitecture

Wave 18.4 removes every standalone dynamic FP8 quantization launch and > 24 MiB
intermediate activation DRAM round-trip from the prefill path (GB10 `716 FLOPs/Byte`
ridge point):

- **W18.4-P1 (opt-in `SPARK_HY41_SPARSE_MLA_BMM_W8A8=1`, `SPARK_HY41_SPARSE_EXTEND_WIN_M=384`; default `0` / `8448`)**:
  In-CTA SMEM single-pass `mla_uk_w8a8_smem_bm32_bn256_hy41_kernel` (`31.125 KiB`)
  and `mla_uv_w8a8_smem_bm32_bn256_hy41_kernel` (`41.125 KiB`) with `BM=32, BN=256`
  and 32-bank bijective `aq ^ ((r >> 2) & 1)` swizzle (kept opt-in after GB10
  locked-clock microbenchmarks showed `W8A16` beating `SMEM W8A8` across `M=384..8192`
  and `WIN_M=8448` avoiding 22x `FlashMLA` launch fragmentation at `128K`).
- **W18.4-P2 (`SPARK_HY41_MROPE_NORM_PTPC_FP8=1` default; `SPARK_HY41_INDEXER_PROJ_FP8=0` opt-in)**:
  `fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41` register-direct PTPC FP8 `q_c` + SWA
  `kv_ptpc` FP8 with `-49.6%` halo wire (`0-ULP` vs Wave 0 BF16 KLD), plus opt-in
  256-MiB slab co-location of `[qkv_a; gate; tk_proj]` and `[q_b; Indexer query_proj]`
  (`-28.5 MiB/rank` when `SPARK_HY41_INDEXER_PROJ_FP8=1`).
- **W18.4-P3 (opt-in `SPARK_HY41_LATENT_UP_W8A8=1`; default `0`)**:
  Fused Dual-Transport `RS_finish` (`OneShot` + `DirectMesh`) `(local + peer) * eff_routed_scale`
  -> PTPC FP8 -> `linear_w8a8_ptpc_res_bf16_hy41` LatentUp (`-14.6 ms/16K` in isolation;
  opt-in to preserve `0.0713` fast / `0.0559` reference W0 BF16 KLD).

Precision profile matrix: `PROFILE=reference` pins `TARGET_LM_HEAD_FP8=0` and
`PREFILL_MOE_MODE=w4a8` (Tier-3 `Bounded KLD <= 0.066` nats); `PROFILE=fast` enables
`W4A4` prefill MoE + shared FP8->FP32 target `lm_head` + Wave 17.3 SparkSpec + baked
`gb10_tp2` AV preset curves + `MROPE_NORM_PTPC_FP8=1`.

## Architecture & Pre-Wired GB10 SM121 Tunings

- **Base Model**: `HYV4FlashForConditionalGeneration` — `42` layers (`1` Dense + `41` LatentMoE `E=512, top-16, H=3072, K_lat=1536, I_moe=1536`, `swiglu_limit=10.0`), `4`-stream **iHC** (`comb = I_4`), `30` SWA MLA (`64h, win=512`) + `12` Sparse MLA (`32h, top-2048`) + `12` `IndexPool` (`ratio=4, 16h x 128d`), `4` `FlashEngram` tables (`0-based L1,11,21,31`, `60.24 GiB` FP8 -> `30.12 GiB/rank`), `27`-layer SigLIP2 ViT (`0.43B`), and `5`-layer `DFly2.1` block drafter (`block_size=8, k=7`, KV + Index Share on `L25,29,33,37,41`).
- **SparkNet v0.9.4 + GB10 CPU Core Isolation**: One-shot DirectMesh RoCE (`<=4 MiB`, `SPARKNET_MULTI_CTA=0`) + Zero-SM DirectMesh async P2P/AllGather/ReduceScatter (`>4 MiB` prefill, `VLLM_DISABLE_PYNCCL=1`) with dedicated GB10 Cortex-X925 pinning (`CPU 19` `sparknet-proxy`, `CPU 18` `VLLM::Worker_TP*`, `CPU 9` `sparknet-mesh`, `CPUs 5..8` `worker_aux`, `CPU 17` `EngineCore`).
- **GB10 UMA Protections**: Zero-hole `256 MiB` unified FP8 slab compaction, host-heap `malloc_trim(0)` + `c10::mi_collect` reclaim, `SPARK_HY41_PF_DISCARD_L2=1` (`24 MiB` `discard.global.L2` dead-scratch clamp), fixed-128 padded `prompt_logprob` chunking (`~62 MiB`), and dual-phase `memguard`.
- **Lossless GLP v1-v4 Co-Serving**: Zero-spill `H=3072` (`threads=384, vec=8, chunks=1, span=8`) TileLang `iHC` projection + `HYV4FlashModelState` (`DeepseekV41ModelState` subclass preserving `lookback_token_ids` and SWA replay) + MLA KV / `IndexPoolCache` block-hash isolation.

## Quickstart

```bash
cp .env.local.example .env.local   # fill in HEAD, WORKER, MASTER, MODEL
WORKER_SYNC_IP=192.168.200.6 ./scripts/build.sh spark-f124 --sync-to spark-ab5b
./scripts/tp2.sh up                # defaults to PROFILE=fast; or PROFILE=reference
./scripts/tp2.sh status
```

## Verification & Active NLL / KLD Baseline Suite (Tier 2 + Tier 3)

- [docs/lossless-standard.md](docs/lossless-standard.md) — Active 2-stage baseline protocol:
  - **Tier 2 (`tools/openrouter_reference.py`)**: Official `Tencent` (`tencent/hy4.1-flash`) `T=0` 80-rollout (`40` prompts x `no_think` + `think`) own-answer corpus (`docs/hy41_own_answers_corpus.json`) + greedy trajectory comparator (`docs/openrouter_t0_rollouts.json`).
  - **Tier 3 (`tools/quality_gate.py`, `tools/verify_c4_m64.py`, `tools/stress_mixed_coserving.py`, `tools/check_spills.py`)**: Local Teacher-Forced NLL/KLD gate (`PROFILE=reference` `Bounded KLD <= 0.066` nats, `|dNLL| <= 0.035`, `KL = 0.000000` speculative verification, Stock `0-ULP` GLP co-serving, `STACK = 0, LOCAL = 0` across all AOT & TileLang kernels).
- [docs/kernel-map.md](docs/kernel-map.md) — GB10 SM121 subsystem & kernel map.
- [docs/rejected.md](docs/rejected.md) — Pre-audited traps and rejected configurations.
- [docs/model.md](docs/model.md) & [docs/ideal-ceiling.md](docs/ideal-ceiling.md) — Architecture facts and roofline ceilings.
