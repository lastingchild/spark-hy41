# spark-hy41 Documentation Index

Architecture references, roofline models, kernel maps, quality standards, and wave-by-wave engineering logs for **Tencent `Hy4.1-flash`** (`Xylolabs/Hy4.1-flash-NVFP4`) TP2 serving on `2x NVIDIA DGX Spark` (GB10, `SM121a`).

## Core Reference Documents

| Document | Contents |
| :--- | :--- |
| [model.md](model.md) | `HYV4FlashForConditionalGeneration` architecture facts: 42 layers, LatentMoE (`E=512, top-16`), 4-stream iHC, 30 SWA + 12 Sparse MLA + IndexPool, 4 FlashEngram tables, SigLIP2 ViT, DFly2.1 drafter |
| [ideal-ceiling.md](ideal-ceiling.md) | GB10 (`SM121a`, 48 SM, `273 GB/s` UMA) analytical prefill & decode rooflines at locked `2.0 GHz` GPU / `3.0 GHz` CPU |
| [kernel-map.md](kernel-map.md) | Complete SM121 CUDA (`csrc/hy41_sm121_ops.cu`), Triton, TileLang, and SparkNet RoCE subsystem & kernel dispatch map |
| [lossless-standard.md](lossless-standard.md) | Tier-2 (`tencent/hy4.1-flash` OpenRouter `T=0` 80-rollout corpus) & Tier-3 Teacher-Forced NLL/KLD quality gates (`PROFILE=reference` `<= 0.066` nats, `KL = 0.000000` spec verify) |
| [rejected.md](rejected.md) | Pre-audited traps, hardware bottlenecks, and rejected optimizations (with root-cause evidence) |

## Wave-by-Wave Engineering & Benchmark History (`docs/sessions/`)

| Wave | Session Log | Summary |
| :--- | :--- | :--- |
| **Wave 20** | [2026-12-28-wave20-dfly21-aci.md](sessions/2026-12-28-wave20-dfly21-aci.md) | Zero-init `DFly2.1-ACI` (`r=512, a=256`, `9.83 MB` replicated PTPC FP8 across `l=0..3` via `try_linear_w8a16_ptpc_bf16`, zero-clone in-place `HYV4DFlyModel.forward`, `STRICT=1` 103-key/12-key loader, and 3-stage `HeadwiseMuonAdamW` CPT + Stage 3 BCE recalibration) |
| **Wave 19** | [2026-12-28-wave19-integration-and-benchmarks.md](sessions/2026-12-28-wave19-integration-and-benchmarks.md) | Full `wave17.3` + `wave18.4` integration, 4-way pre-silicon audit fixes, `212/212` zero-spill & `34/34` GPU parity, locked-clock `PROFILE=fast`/`reference` prefill + KLD & Official 12-Cell `T=0.9` DecodeBench (`6/12` all-time records) |
| **Wave 18.4** | [2026-12-27-wave18-phase4-zero-quant-sm121.md](sessions/2026-12-27-wave18-phase4-zero-quant-sm121.md) | Zero-quant-launch SM121 prefill rearchitecture (`MROPE_NORM_PTPC_FP8`, opt-in SMEM W8A8 Sparse MLA, slab-merged Indexer, fused RS+FP8 LatentUp) |
| **Wave 18.3** | [2026-12-27-wave18-phase3-fp8-alignment.md](sessions/2026-12-27-wave18-phase3-fp8-alignment.md) | `PROFILE=reference` (`INT4 + fp8 option ON`) precision alignment, fused `beta=1` residual `linear_w8a8_ptpc_res_bf16_hy41`, isolated GB10 microbenchmarks |
| **Wave 18.2** | [2026-12-27-wave18-phase2-prefill.md](sessions/2026-12-27-wave18-phase2-prefill.md) | Direct `fp8_ds_mla` KV packing, SWA causal halo, Engram aux-stream prefetch & split-gather P2P, `Z3` RS-hidden LatentUp, `Z5` 1-barrier MoE |
| **Wave 18.1** | [2026-12-27-wave18-phase1-prefill.md](sessions/2026-12-27-wave18-phase1-prefill.md) | Zero-unpack MoE, direct FP8 SWA prefix, intermediate gather skip, Sparse overlap & MoE AG/RS overlap |
| **Wave 17.3** | [2026-12-27-wave17-3-sparkspec-t5-and-av-preset.md](sessions/2026-12-27-wave17-3-sparkspec-t5-and-av-preset.md) | Release-baked strictly concave 41-run GB10 TP=2 AV preset (`0.26 s` init) & opt-in `T5` depth-2 binary bush (`7-hop` `parent_pack`) |
| **Wave 17.2** | [2026-12-27-wave17-2-sparkspec-phase2.md](sessions/2026-12-27-wave17-2-sparkspec-phase2.md) | SparkSpec Phase 2: TC Top-8, in-graph IndexPool phase gate, DCS rolling EMA, unified Plackett-Luce `KL=0` prob-tree verify |
| **Wave 17.1** | [2026-12-27-wave17-sparkspec-phase1.md](sessions/2026-12-27-wave17-sparkspec-phase1.md) | SparkSpec Phase 1: Dynamic `W<=4` bush (`T0..T4`), zero-copy 2B Step-1 TC `out_proj`, multi-sibling `KL=0` verify |
| **Wave 16** | [2026-12-27-wave16-unified-overhaul.md](sessions/2026-12-27-wave16-unified-overhaul.md) | Sparse logical extend, fused iHC+FP8 & SwiGLU+FP8, Layer-0 Dense MLP `M/2` SP (`84/84` 100% SP), `8192`-row SWA sliding buffer, `1<=C<=4` Y-Tree |
| **Wave 15** | [2026-12-27-wave15-plan-and-overhaul.md](sessions/2026-12-27-wave15-plan-and-overhaul.md) | Prefill & decode unification, DFly2.1 on-load PTPC FP8, `W4A8`/`W4A4` dual-profile prefill MoE |
| **Wave 14** | [2026-12-26-wave14-prefill-overhaul.md](sessions/2026-12-26-wave14-prefill-overhaul.md) | Dual-profile (`reference` vs `fast`) architecture and SM121 prefill MoE / MLA overhaul |
| **Wave 13** | [2026-12-26-wave13-dfly21-sidecar-cpt.md](sessions/2026-12-26-wave13-dfly21-sidecar-cpt.md) & [wave13-results](sessions/2026-12-26-wave13-results-and-wave14-prefill-bottlenecks.md) | Non-destructive `DFly2.1` on-policy CPT sidecar (`v3`, `sha256=fb19acd9db6601ec`) and prefill bottleneck breakdown |
| **Wave 10-12** | [Wave 10](sessions/2026-12-26-wave10-track-a-decode-roofline.md) · [Wave 11](sessions/2026-12-26-wave11-step1-prefill-quickwins.md) · [Wave 12](sessions/2026-12-26-wave12-decode-final-tune.md) | Decode roofline tuning, `32 B/row` TP-local stochastic verify (`KL=0`), `1x`-weight butterfly DFly `out_proj`, 64-CTA fused router |
| **Wave 0-9b** | [Wave 0](sessions/2026-12-25-wave0-review-and-sm121-prewire.md) · [Wave 9b](sessions/2026-12-26-wave9b-prefill-overhaul.md) | Initial SM121 bringup, zero-hole 256-MiB FP8 slabs, rolling shard prefetch, and prefill overhaul |
