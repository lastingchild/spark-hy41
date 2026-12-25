# 2026-12-25 — Wave-0 Draft Audit, SM121 Tuning Pre-Wire, and 3-Tier NLL/KLD Baseline Suite

## Summary

While downloading `Xylolabs/Hy4.1-flash-NVFP4` (`153.61 GiB`) onto the external NVMe SSD (`/mnt/ext/models/Xylolabs-Hy4.1-flash-NVFP4`), extracted the exact 4,451-file Python `vllm` tree from `docker.io/vllm/vllm-openai@sha256:bb5faa640fc35eaa108c1bf49c93d78a22e5274ff71e926c8e10bf93a9fac0a1`, audited the initial Wave-0 draft line by line, and pre-wired all proven GB10 (`SM121`) optimizations from `spark-ds41f`, `spark-ernie55`, and `spark-m5nano`.

## Bugs Caught & Fixed Before First Boot

1. **`--kv-cache-dtype fp8` -> `fp8_ds_mla`**: `FlashInferMLASparseSM120Impl` and `HYV4DFlySpeculator` reject `"fp8"` with `NotImplementedError` and require packed `576 B` `fp8_ds_mla`.
2. **`HYV4FlashModelState` base class**: Changed base class from `DefaultModelState` to `DeepseekV41ModelState` so `lookback_token_ids` (`depth=2` required by `FlashEngram`) and SWA bounded replay remain active alongside GLP UVA row marking.
3. **`DFly2.1` + `ModelOptNvFp4Config` startup crash**: Patched `HYV4DFlySpeculatorConfig.adapt_draft_model_config` to clear `draft.quantization = None` when `target.quantization == "modelopt_fp4"` and `spec.quantization is None`, and clamped default `resolve_num_speculative_tokens` to `dfly_logit_correction_num_slots` (`7`).
4. **`kv_cache_utils.py` anchor & `vl_model.py` duplicate hook**: Updated `apply_hy41_hooks.py` to match container `cache_salt_keys` and removed duplicate `vl_model.py` hook (already delegated upstream).
5. **GLP dual-serving entrypoints & unfused iHC**: Wired `BaseServing`, `OpenAIServingChat`, and `OpenAIServingCompletion` (covering Anthropic `/v1/messages` via inheritance), plus `GLPActivationCapture` and unfused `_forward_ihc` steering.
6. **Missing `csrc/` build context & `nvidia-cutlass-dsl 4.8.0` preservation**: Added `csrc/build_ops.py` + `csrc/hy41_sm121_ops.cu` (`STACK=0, LOCAL=0` gate) and upgraded Stage 1 to `CUDA 13.5.37 SBSA` without downgrading `nvidia-cutlass-dsl==4.8.0` required by `flashinfer==0.7.7`.

## Pre-Wired GB10 SM121 Tunings

- **Pure `TP=2` (`ENABLE_EXPERT_PARALLEL=0` default)**: Preserves `LatentUpProjection` `residual.addmm_` accumulation into `shared_experts` and fuses TP reduction + sandwich norm into one `fused_allreduce_rms_norm` (`84` reduces/pass, `0` AllToAll).
- **SparkNet v0.9.4 + GB10 CPU Core Isolation**: Wired `SparknetOneShotAllReduce` (`<=2 MiB` one-shot DirectMesh, `SPARKNET_MULTI_CTA=0`) + 1-hop commutative PyNCCL RDMA (`>2 MiB` prefill) + `VLLM_SHARE_PYNCCL_COMMS=1` + disjoint Cortex-X925 pinning (`CPU 19` `sparknet-proxy`, `CPU 18` `Worker_TP*`, `CPU 9` `sparknet-mesh`, `CPUs 5..8` `worker_aux`, `CPU 17` `EngineCore`).
- **`PROFILE=lossless|fast` MoE & Router Modes**:
  - `lossless`: `SPARK_HY41_NVFP4_MOE_MODE=w4a16` (`W4A16_NVFP4` Marlin FP4xBF16, `KL = 0.0179`), FP32 router.
  - `fast`: `SPARK_HY41_NVFP4_MOE_MODE=w4a4` (`289 TFLOP/s` prefill), `SPARK_HY41_BF16_ROUTER_GEMM=1` (cuBLAS BF16->FP32 Tensor Core Tier 6, avoiding SM121 Tier-7 SIMT FP32 SGEMM).
- **On-Load `DFly2.1` PTPC FP8 (`SPARK_HY41_DFLY_ONLOAD_FP8=1`)**: Converts eligible BF16 DFly dense linears in memory after load via `Fp8PtpcOnlineLinearMethod`, freeing `~340 MiB/rank` of draft DRAM reads per step with `0-ULP` target model distribution.
- **GB10 UMA Protections**: `trim_host_heap()` (`malloc_trim(0)` + `c10::mi_collect`), `SPARK_HY41_PF_DISCARD_L2=1` (`24 MiB` trailing `discard.global.L2`), and fixed-128 padded `prompt_logprob.py` chunking (`~62 MiB`).

## 3-Tier NLL & KLD Baseline Findings

- Live OpenRouter endpoint audit (`tools/openrouter_reference.py probe`) verified that `tencent/hy4.1-flash` is served by `Tencent` (`quant="fp8"`) and `DeepInfra` (`quant="fp4"`), and **neither** exposes `logprobs`/`top_logprobs`.
- Built 3-tier baseline suite: `tools/bf16_layer_oracle.py` (Tier-1 exact layer-streamed official BF16 NLL + top-64 KLD oracle), `tools/openrouter_reference.py` (Tier-2 opt-in `--confirm-paid` `--provider Tencent` `T=0` own-answer corpus harvester), and `tools/quality_gate.py` + `tools/verify_c4_m64.py` + `tools/stress_mixed_coserving.py` + `tools/check_spills.py` (Tier-3 `0-ULP` engine gate).
- Harvested `80/80` official `Tencent` `T=0` rollouts (`nothink=40`, `think=40`) into `docs/openrouter_t0_rollouts.json` and rebuilt `finish_reason`-faithful teacher-forced corpus `docs/hy41_own_answers_corpus.json` (`80` chunks, `170,110` tokens, `synthetic_eos_on_length=0`).

## Pre-Authored Wave-1 Zero-Spill SM121 Layer Kernels (`csrc/hy41_sm121_ops.cu` + `sm121_ops.py`)

Compiled against CUDA 13.5.37 `-gencode=arch=compute_121a,code=sm_121a` (`-Wall -Wextra`, `0` warnings) and verified via `cuobjdump --dump-resource-usage` (`16` kernel symbols, `max_reg=190`, `spilling=0` / `STACK=0, LOCAL=0`):

1. **`sink_mla_extend_bf16` (`32h` SWA + `16h` Sparse, `SPARK_HY41_SM121_MLA_EXTEND={0,1,2}`)**:
   - Inspecting FlashInfer 0.7.7's `sparse_mla_sm120_prefill.cu` revealed `dispatch_v32<ModelType::DSV3_2>` hardcodes `if (topk != 2048) return false;`, causing all `30` SWA layers (`32h/rank`, `topk=512`, `d_qk=576`) to fall back to the multi-pass K-split decode kernel during prefill, while `FlashWindowIndexer` right-aligns valid indices (`511` leading `-1`s at `pos=0`).
   - Authored `sink_mla_extend_bf16_32h_kernel` (`REG=190`) and `sink_mla_extend_bf16_16h_kernel` (`REG=138`, 8-warp K/V split) with 1-pass active-chunk `-1` bitmask compaction (`capacity <= 4096`), `cp.async` double-buffered `656 B` `fp8_ds_mla` KV gather, `m16n8k16` BF16->FP32 Tensor Cores, and direct `[rows, H, 512]` `__stcs` streaming output (`0` transpose buffer).
2. **`roce_oneshot_allreduce_rmsnorm_bf16` (`SPARK_HY41_SM121_ONESHOT_NORM=1`)**:
   - Fuses SparkNet ABI v10 one-shot RoCE AllReduce (`<= 2 MiB`, `TP=2`) + optional residual + FP32 `H=3072` Sandwich RMSNorm into 1 launch (`384` threads, `REG=56`, 3 CTAs/SM, `0-ULP` BF16 intermediate rounding, CUDA-Graph-capturable), eliminating `84` launches and `168 x [T, 3072]` DRAM/L2 transfers per target pass (`return_residual=False` at `attention.py` & `moe.py`).
3. **`topk16_sigmoid_bias_512` (`SPARK_HY41_SM121_ROUTER_TOPK=1`)**:
   - Single-warp-per-token (`128` threads = 4 warps/CTA, `REG=128`, `0 B` SMEM) 512-expert Top-16 sigmoid + expert_bias + renormalize + `routed_scaling_factor` router for both `GroupedTopKRouter` and `FusedTopKBiasRouter`, supporting FP32 & BF16 logits and eliminating `token_expert_indices` allocations.
4. **`fused_sigmoid_gate_mul_bf16` (`SPARK_HY41_SM121_GATE_MUL=1`)**:
   - 128-bit `uint4` (`8 x BF16`/thread, `REG=24`) vectorized `x * sigmoid(gate)` across all `42` Gated MLA layers.
5. **`engram_lookup_norm_bf16` & `engram_gated_update_bf16` (`SPARK_HY41_SM121_ENGRAM=1`)**:
   - Zero-spill SM121 replacements for `FlashEngram` (`L1, L11, L21, L31`): strided-hash `dim=96` FP8/BF16 gather+RMSNorm (`REG=21`) and single-CTA-per-token `4 x 3072` gated update (`REG=72`) loading `value [3072]` once per token instead of `4x`.
