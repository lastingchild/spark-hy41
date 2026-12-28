# spark-hy41

Standalone vLLM + TileLang + GLP v1-v4 runtime for serving **Tencent `Hy4.1-flash`** (`Xylolabs/Hy4.1-flash-NVFP4`, NVFP4 routed LatentMoE + per-row FP8 Engram + PTPC FP8 attention/FFN/`DFly2.1` + BF16 sensitivity-pinned layers) at **TP2** on two **NVIDIA DGX Spark (GB10, SM121a / ARM64)** nodes connected over direct 200GbE ConnectX-7 RoCE.

Modeled after [`spark-ernie55`](https://github.com/lastingchild/spark-ernie55), built from scratch on top of the public ARM64 `vllm/vllm-openai:hy41-flash` base image (`sha256:bb5faa640fc35eaa108c1bf49c93d78a22e5274ff71e926c8e10bf93a9fac0a1`) upgraded in Stage 1 to **CUDA 13.5.37 SBSA + cuBLAS 13.10.0.20**.

## Target Precision Standard & Serving Profile Matrix (`PROFILE=reference` vs `PROFILE=fast`)

- **Target Implementation Level of `PROFILE=reference`**:
  `PROFILE=reference` targets exact precision-budget equivalence with Tencent's official HuggingFace **`tencent/Hy4.1-flash-INT4` checkpoint with vLLM's `fp8` option enabled (`INT4 + fp8 option ON` = `fp8_per_channel` Dense/MLA/Engram/DFly2.1 + per-row `FP8` `63.5B` Engram N-gram tables + `fp8_ds_mla` KV cache)**, fitting comfortably inside `2x 128 GB` GB10 UMA with `15.50 GiB/rank` KV pool (`1.81M+` tokens, `1.73x` `1M` context) while holding Tier-3 `19,574`-token Teacher-Forced **`Bounded KLD <= 0.066` nats** (`0.055923` nats measured vs Wave 0 BF16) and `KL = 0.000000` speculative decoding.
- **`PROFILE=fast` (Default Production Profile)**:
  Shares the exact same `fp8_per_channel` + `Engram FP8` + `fp8_ds_mla` + `KL = 0.000000` foundation as `PROFILE=reference`, while switching `M >= 129` prefill Routed MoE from `W4A8` (`195.5 TFLOP/s`) to **`W4A4` NVFP4 Tensor Cores (`391.1 TFLOP/s`)** and sharing the validated **`FP8 -> FP32` target `lm_head`** (`SPARK_HY41_TARGET_LM_HEAD_FP8=1`, `-177 MiB/rank` UMA).

| Module / Subsystem | Location & Scale | `Hy4.1-flash` (Base) | `Hy4.1-flash-INT4` (Official HF) | `PROFILE=reference` (`INT4 + fp8 option ON`) | `PROFILE=fast` (Default) | `spark-hy41` SM121 Kernel Implementation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MoE Routed Experts** | `L1..L41` (`512` exp/L, Top-16, `~71.3 GiB`) | `BF16` | `W4A8 INT4` (`group_size=128`) | Decode: `W4A16` / Prefill: **`W4A8`** (`w4a8`) | Decode: `W4A16` / Prefill: **`W4A4`** (`w4a4`) | `HummingIndexedExperts` (`M<=64`) + Direct-Humming `1`-barrier `BN=128` `m16n8k32`/`m16n8k64` (`M>=129`); opt-in Block-32 FP8 `W2` buffer (`SPARK_HY41_MOE_W2_BUF_FP8`) |
| **Attention Projections (MLA)** | `L0..L41` (`30L` SWA `64h` + `12L` Sparse `32h`) | `BF16` | `FP8` | **`fp8_per_channel`** (`W8A16` decode / **`W8A8` prefill**) | **`fp8_per_channel`** (`W8A16` decode / **`W8A8` prefill**) | Zero-hole `256 MiB` slabs: `SUBCHUNK_M=1024` Cutlass `W8A8` + fused `beta=1` residual `SWA o_proj` + `W8A16` `W_UK`/`W_UV` (`WIN_M=8448`, opt-in Wave 18.4 SMEM `W8A8` & `12L` slab-merged `Indexer` `W8A8`) |
| **MLA KV Cache** | `L0..L41` (`512` latent + `64` RoPE) | `BF16` | `fp8_ds_mla` (`FP8` + `BF16` `k_pe`) | **`fp8_ds_mla`** (`656 B/tok`) | **`fp8_ds_mla`** (`656 B/tok`) | Wave 18.4 register-direct PTPC FP8 `fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41` (`q_bf16_out=None`) + `<=576`-row SWA FP8 halo (`-49.6%` wire) + `912 B/row` Sparse gather |
| **Logit Correction** | `DFly2.1` `7`-slot rank-`128` head | `BF16` | `W4A8 INT4` | On-load **PTPC FP8** (CPT sidecar compatible) | On-load **PTPC FP8** (CPT sidecar compatible) | Fused SM121 Tensor-Core `dfly_lc_dual_rmsnorm_cat_bf16` + `dfly_out_proj_add_top2/top8_ptpc_bf16` (`KL = 0.000000` target verification) |
| **`DFly2.1` Drafter & Private `lm_head`** | `5` Dense MLA layers (`0.85B`, `k=7`) | `BF16` | `Block-FP8` | On-load **per-channel PTPC FP8** (`34` Dense + `5` `W_UK/W_UV` + `draft.lm_head`) | On-load **per-channel PTPC FP8** (`34` Dense + `5` `W_UK/W_UV` + `draft.lm_head`) | Higher KLD fidelity & decode throughput than `UE8M0` `Block-FP8`; `1 <= C <= 4` Multi-Request `SparkSpec` dynamic bush + `CopyDrafter(31)` |
| **Engram N-gram Tables & `proj`** | `L1, 11, 21, 31` (`63.5B` params) | `BF16` | `BF16` (`118.2 GiB`) | **Per-row `FP8` tables** (`60.24 GiB`) + **`fp8_per_channel` `proj`** (`W8A8` prefill) | **Per-row `FP8` tables** (`60.24 GiB`) + **`fp8_per_channel` `proj`** (`W8A8` prefill) | Cross-layer aux-stream table prefetch (`O5a`) + split-gather async P2P (`O5b`) + zero-`cat` `per_token_fp8_quant_cat2_bf16_hy41` (`Z4`) |
| **Dense FFN / Shared Experts / `LatentDown` & `LatentUp`** | `L0` Dense MLP + `L1..L41` Shared & Latent (`1536 <-> 3072`) | `BF16` | `BF16` (unquantized on disk) | **`fp8_per_channel`** (`W8A16` decode / **`W8A8` prefill**) | **`fp8_per_channel`** (`W8A16` decode / **`W8A8` prefill**) | `L0` `M/2` SP (`84/84` `100%` SP), `O3-AG/RS` RoCE overlap, `Z3` RS-hidden `LatentUp` `addmm_` (opt-in Wave 18.4 fused `RS_finish` -> PTPC FP8 `linear_w8a8_ptpc_res_bf16_hy41`), and fused `beta=1` residual `linear_w8a8_ptpc_res_bf16_hy41` across `41x shared_experts.down1` & `L0.down1` |
| **Sensitivity-Pinned Layers (ViT / Router / Target `lm_head` / `iHC`)** | `27L` SigLIP2 ViT (`0.43B`), `41L` `gate` (`3072->512`), `85x` `iHC`/Norm, `lm_head` | `BF16` / `FP32` | `BF16` / `FP32` (unquantized) | ViT `BF16`, Router `BF16->FP32`, `iHC`/Norm `FP32`, Sparse `Indexer` `head_weight`/`key_proj` `BF16`, **Target `lm_head` `BF16->FP32` pinned** | Same sensitivity pins, with validated **shared `FP8->FP32` Target `lm_head`** (`linear_w8a16_ptpc_f32`) | Preserves expert Top-16 routing stability, multimodal precision, and hyper-connection residual accumulation |

## Highlights

| Subsystem | Implementation | Key Result (`2.0 GHz` GPU / `3.0 GHz` CPU Locked) |
| :--- | :--- | :--- |
| **Zero-SM RoCE DirectMesh** | `SparkNet v0.9.4` (`4 MiB` one-shot decode ring + Zero-SM DirectMesh prefill P2P/AG/RS, `VLLM_DISABLE_PYNCCL=1`, Cortex-X925 `CPU 19/18/9` isolation) | Zero GPU-SM collective overhead; `84/84` (`100%`) Sequence Parallel prefill across all layers |
| **Native `sm_121a` CUDA Suite** | **`212 / 212`** unique compiled AOT kernels (`csrc/hy41_sm121_ops.cu`) verified **`STACK=0, LOCAL=0`** (`0 B` spill) and **`34 / 34`** real-GPU numerical parity | Eliminates register spills across SWA Sink MHA, Sparse Logical Extend, 4-stream iHC+FP8, SwiGLU+FP8, and Direct-Humming MoE |
| **Dual-Profile Prefill Engine** | Zero-hole `256 MiB` FP8 weight slabs (`6.13 GiB`/rank), `MROPE_NORM_PTPC_FP8=1` (`-49.6%` SWA halo wire), `8192`-row sliding SWA `kv_b`, `W4A4` (`fast`) / `W4A8` (`reference`) MoE | **`4,771.5 tok/s`** `4K` / **`4,744.2`** `16K` / **`4,446.2`** `128K` (`29.668 s`, `p95 29.669 s`); `reference` `W0 BF16 KLD` **`0.055923 <= 0.066`** |
| **SparkSpec + Baked AV Preset** | Wave 17.3 dynamic `W <= 4` bush (`T0..T4`, opt-in `T5`), DCS rolling EMA, IndexPool phase gate, `KL = 0.000000` Plackett-Luce `32/64 B/row` TP-local verify, release-baked 41-run GB10 TP=2 AV preset (`0.26 s` init) + `CopyDrafter(31)` | `T=0.9` `2048`-tok: **`structured C=8 651.2`**, **`code C=1 83.4 / C=4 184.6 / C=8 263.0`**, **`prose C=4 98.0 / C=8 138.2 tok/s`** |
| **1M Context KV & UMA Safety** | `15.50 GiB`/rank `fp8_ds_mla` KV (`1,810,202` tokens = `1.73x` `1M` context), 3-bucket packed SWA states, rolling `os.preadv` + `POSIX_FADV_DONTNEED` load, `discard.global.L2`, dual-phase `memguard` | `0` OOM through `128K` prefill (`5.9 / 7.2 GiB` post-128K `MemAvailable`), `~2m17s` cold boot |
| **Lossless GLP v1-v4 Co-Serving** | Zero-spill `H=3072` (`threads=384, vec=8`) TileLang `iHC` projection (`msuiche/weightless` spec v1-v4) + `HYV4FlashModelState` + MLA KV / `IndexPoolCache` block-hash salt isolation | Co-serves `0-ULP` stock `Hy4.1-flash` and steered `Hy4.1-flash-weightless` on one engine |

Wave-by-wave engineering history, kernel timings, and rejected experiments are documented in [docs/README.md](docs/README.md), [docs/kernel-map.md](docs/kernel-map.md), and [docs/rejected.md](docs/rejected.md).

## Verified TP2 Benchmarks (2x DGX Spark GB10, Wave 19 `ebc9b33`)

All results below were measured on `2x DGX Spark` (`spark-f124` + `spark-ab5b`) under **strictly locked clocks** (**`GPU 2,000 MHz`** `1,989/1,995 MHz` PLL cap, **`CPU 3,000 MHz`** `2,808 MHz` cap, thermally gated `GPU <= 60 C, CPU <= 70 C`, `1M` context, `KV_CACHE_MAX_BYTES=15.50 GiB`, `CPT v3` DFly2.1 sidecar `sha256=fb19acd9db6601ec`). Full ablation tables and audit details are recorded in [docs/sessions/2026-12-28-wave19-integration-and-benchmarks.md](docs/sessions/2026-12-28-wave19-integration-and-benchmarks.md).

### Prefill Throughput & Teacher-Forced Quality (`sparkDash PrefillBench` + `quality_gate.py`)

| Context / Metric | `PROFILE=fast` (Default, `W4A4` MoE) | `PROFILE=reference` (`W4A8` MoE, `BF16 lm_head`) |
| :--- | :---: | :---: |
| **`4K` (`4,126` tok, `n=3`)** | `1.047 s` med (`3,942.4` raw / **`4,771.5 cal tok/s`**) | **`1.132 s`** med (`3,645.0` raw / **`4,326.9 cal tok/s`**) |
| **`8K` (`8,230` tok, `n=3`)** | `1.938 s` med (`4,246.6` raw / **`4,686.3 cal tok/s`**) | - |
| **`16K` (`16,414` tok, `n=3`)** | `3.642 s` med (`4,507.3` raw / **`4,744.2 cal tok/s`**) | `4.010 s` med (`4,093.3` raw / **`4,283.9 cal tok/s`**) |
| **`32K` (`32,806` tok, `n=3`)** | `7.209 s` med (`4,550.7` raw / **`4,668.4 cal tok/s`**) | - |
| **`64K` (`65,566` tok, `n=2`)** | `14.533 s` (`4,511.4` raw / **`4,568.6 cal tok/s`**) | `15.926 s` (`4,116.9` raw / **`4,163.6 cal tok/s`**) |
| **`128K` (`131,110` tok, warm `n=2`)** | **`29.668 s`** (`p95 29.669 s`, `4,419.2` raw / **`4,446.2 cal tok/s`**) | - |
| **W0 BF16 TF KLD (`19,574` tok)** | **`0.071312` nats** (`signed dNLL +0.0041`, `Top-1 94.02%`) | **`0.055923 <= 0.066` PASS** (`signed dNLL -0.0038`, `Top-1 95.06%`) |

### Decode Throughput (`sparkDash DecodeBench`, `max_tokens=2048`, `thinking=false`, `T=0.9`, `top_p=1.0`, `CPT v3`)

| Prompt Type | `C=1` (`n=10`) | `C=2` (`n=5`, per-stream / agg) | `C=4` (`n=1`, per-stream / agg) | `C=8` (`n=1`, per-stream / agg) | `C=1` TTFT (`p50`/`p95`) · ITL (`p50`/`p95`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`structured`** (`count 1->200`) | **`140.6 tok/s`** (`sd=0.3`) | `121.7` / **`240.0 tok/s`** (`med 242.9`) | `97.9` / **`387.9 tok/s`** | `81.4` / **`651.2 tok/s`** | `190.3 / 195.8 ms` · `55.0 / 61.0 ms` |
| **`code`** | **`83.4 tok/s`** (`sd=3.8`) | `62.0` / **`120.3 tok/s`** | `46.8` / **`184.6 tok/s`** | `33.8` / **`263.0 tok/s`** | `167.6 / 178.7 ms` · `60.1 / 66.9 ms` |
| **`prose`** | **`37.8 tok/s`** (`sd=1.1`) | `31.6` / **`59.0 tok/s`** (`med 60.1`) | `25.3` / **`98.0 tok/s`** | `18.6` / **`138.2 tok/s`** | `170.8 / 177.3 ms` · `48.0 / 56.0 ms` |

## Wave 18 Phase 4 & Wave 19 Silicon-Tuned Defaults

Wave 18.4 introduced three zero-quant-launch prefill pillars that were microbenchmarked and ablated end-to-end on locked GB10 silicon in Wave 19 (`ebc9b33`):

- **W18.4-P1 (opt-in `SPARK_HY41_SPARSE_MLA_BMM_W8A8=1`, `SPARK_HY41_SPARSE_EXTEND_WIN_M=384`; default `0` / `8448`)**:
  In-CTA SMEM single-pass `mla_uk_w8a8_smem_bm32_bn256_hy41_kernel` (`31.125 KiB`) and `mla_uv_w8a8_smem_bm32_bn256_hy41_kernel` (`41.125 KiB`) with `BM=32, BN=256` and 32-bank bijective `aq ^ ((r >> 2) & 1)` swizzle (kept opt-in after GB10 locked-clock microbenchmarks showed `W8A16` beating `SMEM W8A8` across `M=384..8192` and `WIN_M=8448` avoiding 22x `FlashMLA` launch fragmentation at `128K`).
- **W18.4-P2 (`SPARK_HY41_MROPE_NORM_PTPC_FP8=1` default; `SPARK_HY41_INDEXER_PROJ_FP8=0` opt-in)**:
  `fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41` register-direct PTPC FP8 `q_c` + SWA `kv_ptpc` FP8 with `-49.6%` halo wire (`0-ULP` vs Wave 0 BF16 KLD), plus opt-in 256-MiB slab co-location of `[qkv_a; gate; tk_proj]` and `[q_b; Indexer query_proj]` (`-28.5 MiB/rank` when `SPARK_HY41_INDEXER_PROJ_FP8=1`).
- **W18.4-P3 (opt-in `SPARK_HY41_LATENT_UP_W8A8=1`; default `0`)**:
  Fused Dual-Transport `RS_finish` (`OneShot` + `DirectMesh`) `(local + peer) * eff_routed_scale` -> PTPC FP8 -> `linear_w8a8_ptpc_res_bf16_hy41` LatentUp (`-14.6 ms/16K` in isolation; opt-in to preserve `0.0713` fast / `0.0559` reference W0 BF16 KLD).

## Architecture & Pre-Wired GB10 SM121 Tunings

- **Base Model**: `HYV4FlashForConditionalGeneration` — `42` layers (`1` Dense + `41` LatentMoE `E=512, top-16, H=3072, K_lat=1536, I_moe=1536`, `swiglu_limit=10.0`), `4`-stream **iHC** (`comb = I_4`), `30` SWA MLA (`64h, win=512`) + `12` Sparse MLA (`32h, top-2048`) + `12` `IndexPool` (`ratio=4, 16h x 128d`), `4` `FlashEngram` tables (`0-based L1,11,21,31`, `60.24 GiB` FP8 -> `30.12 GiB/rank`), `27`-layer SigLIP2 ViT (`0.43B`), and `5`-layer `DFly2.1` block drafter (`block_size=8, k=7`, KV + Index Share on `L25,29,33,37,41`).
- **SparkNet v0.9.4 + GB10 CPU Core Isolation**: One-shot DirectMesh RoCE (`<=4 MiB`, `SPARKNET_MULTI_CTA=0`) + Zero-SM DirectMesh async P2P/AllGather/ReduceScatter (`>4 MiB` prefill, `VLLM_DISABLE_PYNCCL=1`) with dedicated GB10 Cortex-X925 pinning (`CPU 19` `sparknet-proxy`, `CPU 18` `VLLM::Worker_TP*`, `CPU 9` `sparknet-mesh`, `CPUs 5..8` `worker_aux`, `CPU 17` `EngineCore`).
- **GB10 UMA Protections**: Zero-hole `256 MiB` unified FP8 slab compaction, host-heap `malloc_trim(0)` + `c10::mi_collect` reclaim, `SPARK_HY41_PF_DISCARD_L2=1` (`24 MiB` `discard.global.L2` dead-scratch clamp), fixed-128 padded `prompt_logprob` chunking (`~62 MiB`), and dual-phase `memguard`.
- **Lossless GLP v1-v4 Co-Serving**: Zero-spill `H=3072` (`threads=384, vec=8, chunks=1, span=8`) TileLang `iHC` projection + `HYV4FlashModelState` (`DeepseekV41ModelState` subclass preserving `lookback_token_ids` and SWA replay) + MLA KV / `IndexPoolCache` block-hash isolation.

## Quickstart

### Prerequisites (both DGX Spark nodes)

- **UEFI Display Reserved Memory = `0.5 GB`** (`MemTotal ~123.2 GiB`) on both nodes so `81.1 GiB` model weights + `15.5 GiB` KV cache + CUDA graphs + `128K` prefill headroom fit cleanly inside GB10 UMA.
- **Direct 200GbE ConnectX-7 RoCE link** configured between `HEAD` and `WORKER` (with `kho=off` on DGX OS kernel `7.0+` and headless `multi-user.target` recommended).
- **Verified Host Environment**: Ubuntu `24.04.5 LTS` / DGX OS `7.6.0`, Kernel `7.0.0-1025-nvidia` (`kho=off`), NVIDIA Driver `580.178.04` (container CUDA `13.5.37` SBSA), ConnectX-7 FW `28.45.4028`, Docker `29.6.2` + NVIDIA Container Toolkit `1.20.2`.

### 1. Download Checkpoint (both nodes)

```bash
huggingface-cli download Xylolabs/Hy4.1-flash-NVFP4 \
  --local-dir "$HOME/models/Xylolabs-Hy4.1-flash-NVFP4"
```

### 2. Build & Sync Standalone Image

```bash
cp .env.local.example .env.local   # fill in HEAD, WORKER, MASTER, WORKER_SYNC_IP, API_HOST, MODEL
WORKER_SYNC_IP=192.168.200.6 ./scripts/build.sh spark-f124 --sync-to spark-ab5b
```

> **Tip**: Because `COPY overlay/` and `apply_hy41_hooks.py` sit at the end of the `runtime` stage, Python-only rebuilds reuse the compiled `hy41_sm121_ops.so`, `TileLang`, and `SparkNet` layers and finish in seconds.

### 3. Serve `Hy4.1-flash` at TP2

```bash
./scripts/tp2.sh up                # defaults to PROFILE=fast (W4A4 prefill MoE + FP8 target lm_head)
PROFILE=reference ./scripts/tp2.sh up  # official INT4+FP8 reference alignment (W4A8 + BF16 lm_head)
./scripts/tp2.sh status
./scripts/tp2.sh logs head
```

- **Optional DFly2.1 CPT Sidecar**: Set `DFLY_OVERRIDE_PATH=/path/to/dfly21_override.safetensors` in `.env.local` (mounted read-only on both nodes).
- **Optional Weightless GLP v1-v4 Dual-Serving**: Set `WEIGHTLESS_STEER_PATH=/path/to/vector.gguf` and `WEIGHTLESS_STEER_MODEL=Hy4.1-flash-weightless` in `.env.local` to co-serve `0-ULP` stock `Hy4.1-flash` alongside the steered alias with isolated KV prefix-cache salts.
- **Container Privileges**: `scripts/tp2.sh` uses `--network=host`, `--ipc=host`, `--cap-add=IPC_LOCK`, `--ulimit=memlock=-1:-1`, and `/dev/infiniband` passthrough for direct ConnectX-7 RoCE/RDMA (`ibverbs`) and shared-memory IPC.

### 4. Verify & Benchmark

```bash
python3 tools/bench_sparkdash_protocol.py --url http://<api-host>:8100 --mode all --cool-nodes spark-head,spark-worker
python3 tools/quality_gate.py tf-collect --url http://<api-host>:8100 --out run_tf.json
python3 tools/quality_gate.py tf-compare base_tf.json run_tf.json
```

## Verification & Active NLL / KLD Baseline Suite (Tier 2 + Tier 3)

- [docs/lossless-standard.md](docs/lossless-standard.md) — Active 2-stage baseline protocol:
  - **Tier 2 (`tools/openrouter_reference.py`)**: Official `Tencent` (`tencent/hy4.1-flash`) `T=0` 80-rollout (`40` prompts x `no_think` + `think`) own-answer corpus (`docs/hy41_own_answers_corpus.json`) + greedy trajectory comparator (`docs/openrouter_t0_rollouts.json`).
  - **Tier 3 (`tools/quality_gate.py`, `tools/verify_c4_m64.py`, `tools/stress_mixed_coserving.py`, `tools/check_spills.py`)**: Local Teacher-Forced NLL/KLD gate (`PROFILE=reference` `Bounded KLD <= 0.066` nats, `|dNLL| <= 0.035`, `KL = 0.000000` speculative verification, Stock `0-ULP` GLP co-serving, `STACK = 0, LOCAL = 0` across all `212` AOT & TileLang kernels).
- [docs/kernel-map.md](docs/kernel-map.md) — GB10 SM121 subsystem & kernel map.
- [docs/rejected.md](docs/rejected.md) — Pre-audited traps and rejected configurations.
- [docs/model.md](docs/model.md) & [docs/ideal-ceiling.md](docs/ideal-ceiling.md) — Architecture facts and roofline ceilings.

## Repository Layout

```text
spark-hy41/
├── Dockerfile              # Multi-stage standalone build from public vllm/vllm-openai:hy41-flash
├── LICENSE                 # MIT + NO CLAUDE License (MITNC-1.0)
├── LICENSE-MITNC-1.0       # MIT + NO CLAUDE License (MITNC-1.0)
├── LICENSE-APACHE-2.0      # Apache-2.0 (upstream / third-party code)
├── NOTICE                  # Upstream attributions & licensing scope
├── csrc/                   # Native SM121 (sm_121a) C++/CUDA custom ops (hy41_sm121_ops.cu, 212 kernels, 0 spills)
├── docs/                   # Architecture, rooflines, kernel map, quality gates, and Wave 0-19 session logs
├── overlay/                # vLLM Hy4.1-flash SM121 ops, SparkSpec, CopyDrafter, startup accel & GLP v1-v4
├── patches/                # Hook patcher (apply_hy41_hooks.py) and patches for sparknet, tilelang, tile_kernels, flashinfer
├── requirements/           # Hash-locked CUDA 13.5 SBSA packages & build constraints
├── scripts/                # build.sh, tp2.sh, and helper launch scripts
└── tools/                  # Benchmarks, quality_gate.py, spill checker, kernel parity & Wave 9c-19 test suites
```

## License & Attribution

This repository uses a mixed licensing structure to respect upstream licenses:

- **First-party code, SM121 kernels, scripts, tools, and documentation** (marked with `SPDX-License-Identifier: LicenseRef-MITNC-1.0`) are licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE-MITNC-1.0), a source-available license that grants MIT-style permissions to everyone except Anthropic, PBC and its affiliates/models. Using the Claude Code CLI solely as a local harness with non-Anthropic third-party or self-hosted models (without sending the code to Anthropic APIs/servers) is explicitly permitted.
- **Third-party / upstream code, packaging recipes, and patches** (`spark-ds41f`-derived `Dockerfile`/`requirements/` and GLP runtime adaptations `overlay/vllm/models/hy_v4_flash/{glp.py,tilelang_glp.py}` implementing [`msuiche/weightless`](https://github.com/msuiche/weightless) GLP spec v1-v4, `ds41-fast` prefill L2 discard adaptations, `overlay/vllm/` upstream base, `patches/sparknet-v0.9.4-multicta.patch`, `patches/tilelang/`, `patches/tile_kernels/`, and upstream diff context) remain under their original licenses ([Apache License 2.0](LICENSE-APACHE-2.0), MIT, BSD-3-Clause).

See [NOTICE](NOTICE) for full upstream attributions (`lastingchild/spark-ernie55`, `christopherowen/spark-ds41f`, `christopherowen/dgx-spark-networking`, `msuiche/weightless` / `weightle.ss`, `knapcio/ds41-fast`, `vllm-project/vllm`, `Tencent` `Hy4.1-flash`, `Xylolabs/Hy4.1-flash-NVFP4`, `tile-ai/tilelang`, `deepseek-ai/TileKernels`, `NVIDIA/cutlass`, `flashinfer-ai/flashinfer`) and licensing scope details.
