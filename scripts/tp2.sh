#!/usr/bin/env bash
# Serve Tencent Hy4.1-flash (NVFP4 + FP8 Engram + BF16/FP8 DFly2.1) at TP2 on two DGX Sparks.
#   scripts/tp2.sh up [image] [extra serve args...]
#   scripts/tp2.sh down | logs [head|worker] | status | guard [steady|stop]
#
# Profiles (2 serving profiles; fp8_per_channel + full DFly2.1 FP8 are always ON by default):
#   PROFILE=fast (default) : fp8_per_channel (334x Target + 4x Engram + full DFly2.1 FP8, W8A16 decode / W8A8 prefill) +
#                            W4A16 decode / W4A4 prefill MoE (SPARK_HY41_PREFILL_MOE_MODE=w4a4) +
#                            validated shared FP8->FP32 target lm_head (SPARK_HY41_TARGET_LM_HEAD_FP8=1) +
#                            KL=0 speculative decoding
#   PROFILE=reference      : Official Hy4.1-flash-INT4 spec lossless serving: fp8_per_channel (334x Target + 4x Engram +
#                            full DFly2.1 FP8, W8A16 decode / W8A8 prefill) + W4A16 decode / W4A8 prefill MoE
#                            (SPARK_HY41_PREFILL_MOE_MODE=w4a8) + BF16->FP32 target lm_head pinned
#                            (SPARK_HY41_TARGET_LM_HEAD_FP8=0) + KL=0 speculative decoding
#
# Configure cluster nodes via environment variables or a gitignored .env.local file
# (see .env.local.example).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

REV="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo wave0)"
DEFAULT_IMAGE="${IMAGE_NAME:-spark-hy41}:${REV}"

HEAD="${HEAD:-spark-f124}"
WORKER="${WORKER:-spark-ab5b}"
MASTER="${MASTER:-192.168.200.5}"
API_HOST="${API_HOST:-192.168.0.107}"
API_PORT="${API_PORT:-8100}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Hy4.1-flash}"
WEIGHTLESS_STEER_PATH="${WEIGHTLESS_STEER_PATH:-}"
WEIGHTLESS_STEER_MODEL="${WEIGHTLESS_STEER_MODEL:-Hy4.1-flash-weightless}"
WEIGHTLESS_STEER_ALPHA="${WEIGHTLESS_STEER_ALPHA:-}"
if [ -z "${WEIGHTLESS_STEER_GENERATION_DEFAULTS+x}" ]; then
  WEIGHTLESS_STEER_GENERATION_DEFAULTS='{"temperature":0.6,"top_p":0.95}'
fi
DFLY_OVERRIDE_PATH="${DFLY_OVERRIDE_PATH:-${SPARK_HY41_DFLY_WEIGHTS_OVERRIDE:-}}"
SPARK_HY41_DFLY_OVERRIDE_STRICT="${SPARK_HY41_DFLY_OVERRIDE_STRICT:-1}"
MODEL="${MODEL:-$HOME/models/Xylolabs-Hy4.1-flash-NVFP4}"
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/spark-hy41-jit}"
NAME="${CONTAINER_NAME:-hy41-tp2}"
MODEL="${MODEL/#\~/$HOME}"
CACHE_DIR="${CACHE_DIR/#\~/$HOME}"
WEIGHTLESS_STEER_PATH="${WEIGHTLESS_STEER_PATH/#\~/$HOME}"
DFLY_OVERRIDE_PATH="${DFLY_OVERRIDE_PATH/#\~/$HOME}"

_QCFG_PTPC_DEFAULT='{"targets":{"language_model.model.layers.*.self_attn.fused_qkv_a_proj":"fp8_per_channel","language_model.model.layers.*.self_attn.q_b_proj":"fp8_per_channel","language_model.model.layers.*.self_attn.linear_gate":"fp8_per_channel","language_model.model.layers.*.self_attn.o_proj":"fp8_per_channel","language_model.model.layers.0.mlp.gate_up_proj":"fp8_per_channel","language_model.model.layers.0.mlp.down_proj":"fp8_per_channel","language_model.model.layers.*.mlp.routed_expert_down_proj":"fp8_per_channel","language_model.model.layers.*.mlp.routed_expert_up_proj":"fp8_per_channel","language_model.model.layers.*.mlp.shared_experts.gate_up_proj":"fp8_per_channel","language_model.model.layers.*.mlp.shared_experts.down_proj":"fp8_per_channel"}}'
_KCFG_HUMMING_DEFAULT='{"linear_backend_per_quant":{"fp8_w8a8":"humming"}}'

PROFILE="${PROFILE:-fast}"
case "$PROFILE" in
  reference|fast)
    _DEF_MOE_MODE="w4a16"
    _DEF_MOE_BACKEND="humming"
    _DEF_BF16_ROUTER="1"
    _DEF_DFLY_FP8="1"
    _DEF_DFLY_TOPK_PROB="0"
    _DEF_DFLY_TEMP_SCALE="0.75"
    _DEF_DFLY_FUSED_LC="1"
    _DEF_DFLY_SURVIVAL_GATE="0"
    _DEF_DFLY_L2_PERSIST="0"
    _DEF_ENGRAM_FP8="1"
    _DEF_MLA_EXTEND="2"
    _DEF_ONESHOT_NORM="1"
    _DEF_ONESHOT_IHC_FUSED="1"
    _DEF_ROUTER_TOPK="1"
    _DEF_FUSED_ROUTER="1"
    _DEF_GATE_MUL="1"
    _DEF_ENGRAM="1"
    _DEF_ENGRAM_PREFETCH="1"
    _DEF_MLA_BMM_FP8="1"
    _DEF_YTREE="1"
    _DEF_TARGET_LOCAL_GREEDY="1"
    _DEF_TARGET_LOCAL_STOCHASTIC="1"
    if [ "$PROFILE" = "reference" ]; then
      _DEF_PREFILL_MOE_MODE="w4a8"
      _DEF_TARGET_LM_HEAD_FP8="0"
    else
      _DEF_PREFILL_MOE_MODE="w4a4"
      _DEF_TARGET_LM_HEAD_FP8="1"
    fi
    _DEF_COPY_DRAFTER="1"
    _DEF_MROPE_NORM="1"
    _DEF_MOE_MUL_SUM="1"
    _DEF_SWA_MHA_PREFILL="1"
    _DEF_SPARSE_MHA_PREFILL="1"
    _DEF_UNIFIED_PTPC_FP8="1"
    _DEF_PTPC_DECODE_PAIR="1"
    _DEF_PTPC_GATED_O_PROJ="0"
    _DEF_ENGRAM_CARRY="1"
    _DEF_PACK_SWA_STATE="1"
    _DEF_COMPACT_DFLY="1"
    _DEF_PREFILL_DENSE_W8A8="1"
    _DEF_PREFILL_SP="1"
    _DEF_SWA_SP_FULL_HEADS="1"
    _DEF_SPARSE_SP_FULL_HEADS="1"
    _DEF_MOE_SP_LOCAL_LATENT="1"
    _DEF_ASYNC_DIRECT_MESH_RS="1"
    _DEF_ENGRAM_SP_ALL2ALL="1"
    _DEF_SP_FINAL_TAIL_GATHER="1"
    _DEF_PREFILL_PACKED_FP4_MOE="0"
    _DEF_FINE_DECODE_GRAPHS="0"
    _DEF_AV_MIN_SURVIVAL="0.08"
    _DEF_AV_VERIFY_COST_SCALE="2.6"
    _DEF_AV_TEMP_BETA="0.0"
    _DEF_AV_RESPECT_CG_CAP="0"
    _DEF_YTREE_TEMP_BETA="0.0"
    _DEF_SPEC_CONFIG='{"method":"dfly","num_speculative_tokens":7,"enable_adaptive_verification":true}'
    _DEF_KERNEL_CONFIG="$_KCFG_HUMMING_DEFAULT"
    _DEF_QUANT_CONFIG="$_QCFG_PTPC_DEFAULT"
    ;;
  *)
    echo "Unknown PROFILE='$PROFILE' (expected fast or reference)" >&2
    exit 2
    ;;
esac

SPARK_HY41_NVFP4_MOE_MODE="${SPARK_HY41_NVFP4_MOE_MODE:-$_DEF_MOE_MODE}"
SPARK_HY41_MOE_BACKEND="${SPARK_HY41_MOE_BACKEND-$_DEF_MOE_BACKEND}"
SPARK_HY41_BF16_ROUTER_GEMM="${SPARK_HY41_BF16_ROUTER_GEMM:-$_DEF_BF16_ROUTER}"
SPARK_HY41_DFLY_ONLOAD_FP8="${SPARK_HY41_DFLY_ONLOAD_FP8:-$_DEF_DFLY_FP8}"
_DEF_DFLY_LM_HEAD_FP8="$_DEF_DFLY_FP8"
if [[ "${QUANT_CONFIG-$_DEF_QUANT_CONFIG}" == *'"language_model.lm_head"'* ]]; then
  _DEF_DFLY_LM_HEAD_FP8="0"
fi
SPARK_HY41_DFLY_LM_HEAD_FP8="${SPARK_HY41_DFLY_LM_HEAD_FP8:-$_DEF_DFLY_LM_HEAD_FP8}"
SPARK_HY41_DFLY_LOCAL_ARGMAX="${SPARK_HY41_DFLY_LOCAL_ARGMAX:-1}"
SPARK_HY41_DFLY_TOPK_PROB="${SPARK_HY41_DFLY_TOPK_PROB:-$_DEF_DFLY_TOPK_PROB}"
SPARK_HY41_DFLY_TEMP_SCALE="${SPARK_HY41_DFLY_TEMP_SCALE:-$_DEF_DFLY_TEMP_SCALE}"
SPARK_HY41_DFLY_FUSED_LC="${SPARK_HY41_DFLY_FUSED_LC:-$_DEF_DFLY_FUSED_LC}"
SPARK_HY41_DFLY_SURVIVAL_GATE="${SPARK_HY41_DFLY_SURVIVAL_GATE:-$_DEF_DFLY_SURVIVAL_GATE}"
SPARK_HY41_DFLY_SURVIVAL_MIN_KEEP="${SPARK_HY41_DFLY_SURVIVAL_MIN_KEEP:-3}"
SPARK_HY41_DFLY_FUSED_OUT_PROJ_MAX_B="${SPARK_HY41_DFLY_FUSED_OUT_PROJ_MAX_B:-1}"
SPARK_HY41_DFLY_L2_PERSIST="${SPARK_HY41_DFLY_L2_PERSIST:-$_DEF_DFLY_L2_PERSIST}"
SPARK_HY41_LATENT_UP_COMMUTATIVE="${SPARK_HY41_LATENT_UP_COMMUTATIVE:-1}"
SPARK_HY41_MLA_BMM_FP8="${SPARK_HY41_MLA_BMM_FP8:-$_DEF_MLA_BMM_FP8}"
SPARK_HY41_MLA_BMM_W8A16_MAX_M="${SPARK_HY41_MLA_BMM_W8A16_MAX_M:-0}"
SPARK_HY41_UNIFIED_PTPC_FP8="${SPARK_HY41_UNIFIED_PTPC_FP8:-$_DEF_UNIFIED_PTPC_FP8}"
SPARK_HY41_PTPC_DECODE_PAIR="${SPARK_HY41_PTPC_DECODE_PAIR:-$_DEF_PTPC_DECODE_PAIR}"
SPARK_HY41_PTPC_GATED_O_PROJ="${SPARK_HY41_PTPC_GATED_O_PROJ:-$_DEF_PTPC_GATED_O_PROJ}"
SPARK_HY41_W8A16_PTPC_DEQUANT_MIN_M="${SPARK_HY41_W8A16_PTPC_DEQUANT_MIN_M:-128}"
SPARK_HY41_ENGRAM_ONLOAD_FP8="${SPARK_HY41_ENGRAM_ONLOAD_FP8:-$_DEF_ENGRAM_FP8}"
SPARK_HY41_INPLACE_MQA_Q_CAT="${SPARK_HY41_INPLACE_MQA_Q_CAT:-1}"
SPARK_HY41_PF_DISCARD_L2="${SPARK_HY41_PF_DISCARD_L2:-1}"
SPARK_HY41_PROMPT_LOGPROB_CHUNK="${SPARK_HY41_PROMPT_LOGPROB_CHUNK:-128}"
SPARK_HY41_SM121_MLA_EXTEND="${SPARK_HY41_SM121_MLA_EXTEND:-$_DEF_MLA_EXTEND}"
SPARK_HY41_SM121_MLA_SWA_MIN_ROWS="${SPARK_HY41_SM121_MLA_SWA_MIN_ROWS:-65}"
SPARK_HY41_SM121_MLA_SPARSE_MIN_ROWS="${SPARK_HY41_SM121_MLA_SPARSE_MIN_ROWS:-65}"
SPARK_HY41_SM121_ONESHOT_NORM="${SPARK_HY41_SM121_ONESHOT_NORM:-$_DEF_ONESHOT_NORM}"
SPARK_HY41_SM121_ONESHOT_IHC_FUSED="${SPARK_HY41_SM121_ONESHOT_IHC_FUSED:-$_DEF_ONESHOT_IHC_FUSED}"
SPARK_HY41_SM121_ROCE_SPLIT_PREFILL="${SPARK_HY41_SM121_ROCE_SPLIT_PREFILL:-1}"
SPARK_HY41_SM121_ROCE_SPLIT_MIN_ROWS="${SPARK_HY41_SM121_ROCE_SPLIT_MIN_ROWS:-89}"
SPARK_HY41_SM121_ROUTER_TOPK="${SPARK_HY41_SM121_ROUTER_TOPK:-$_DEF_ROUTER_TOPK}"
SPARK_HY41_SM121_FUSED_ROUTER="${SPARK_HY41_SM121_FUSED_ROUTER:-$_DEF_FUSED_ROUTER}"
SPARK_HY41_SM121_GATE_MUL="${SPARK_HY41_SM121_GATE_MUL:-$_DEF_GATE_MUL}"
SPARK_HY41_SM121_ENGRAM="${SPARK_HY41_SM121_ENGRAM:-$_DEF_ENGRAM}"
SPARK_HY41_SM121_ENGRAM_CARRY="${SPARK_HY41_SM121_ENGRAM_CARRY:-$_DEF_ENGRAM_CARRY}"
SPARK_HY41_SM121_ENGRAM_PREFETCH="${SPARK_HY41_SM121_ENGRAM_PREFETCH:-$_DEF_ENGRAM_PREFETCH}"
SPARK_HY41_SM121_MOE_SWIGLU="${SPARK_HY41_SM121_MOE_SWIGLU:-1}"
SPARK_HY41_SM121_IHC_BOUNDARY="${SPARK_HY41_SM121_IHC_BOUNDARY:-1}"
SPARK_HY41_SM121_IHC_INPLACE="${SPARK_HY41_SM121_IHC_INPLACE:-1}"
SPARK_HY41_SM121_IHC_MIN_ROWS="${SPARK_HY41_SM121_IHC_MIN_ROWS:-1}"
SPARK_HY41_SM121_W8A16_BLOCK="${SPARK_HY41_SM121_W8A16_BLOCK:-1}"
SPARK_HY41_SM121_W8A16_MAX_M="${SPARK_HY41_SM121_W8A16_MAX_M:-64}"
SPARK_HY41_SM121_MROPE_NORM="${SPARK_HY41_SM121_MROPE_NORM:-$_DEF_MROPE_NORM}"
SPARK_HY41_SM121_MOE_MUL_SUM="${SPARK_HY41_SM121_MOE_MUL_SUM:-$_DEF_MOE_MUL_SUM}"
SPARK_HY41_SM121_MOE_MUL_SUM_MAX_M="${SPARK_HY41_SM121_MOE_MUL_SUM_MAX_M:-0}"
SPARK_HY41_SM121_SWA_MHA_PREFILL="${SPARK_HY41_SM121_SWA_MHA_PREFILL:-$_DEF_SWA_MHA_PREFILL}"
SPARK_HY41_SM121_SWA_MHA_MIN_M="${SPARK_HY41_SM121_SWA_MHA_MIN_M:-65}"
SPARK_HY41_SM121_SPARSE_MHA_PREFILL="${SPARK_HY41_SM121_SPARSE_MHA_PREFILL:-$_DEF_SPARSE_MHA_PREFILL}"
SPARK_HY41_SM121_SPARSE_MHA_MAX_SEQ_LEN="${SPARK_HY41_SM121_SPARSE_MHA_MAX_SEQ_LEN:-2048}"
SPARK_HY41_PREFILL_DENSE_W8A8="${SPARK_HY41_PREFILL_DENSE_W8A8:-$_DEF_PREFILL_DENSE_W8A8}"
SPARK_HY41_PREFILL_W8A8_MIN_M="${SPARK_HY41_PREFILL_W8A8_MIN_M:-129}"
SPARK_HY41_PREFILL_W8A8_SUBCHUNK_M="${SPARK_HY41_PREFILL_W8A8_SUBCHUNK_M:-1024}"
SPARK_HY41_PREFILL_SP="${SPARK_HY41_PREFILL_SP:-$_DEF_PREFILL_SP}"
SPARK_HY41_PREFILL_SP_MIN_M="${SPARK_HY41_PREFILL_SP_MIN_M:-512}"
SPARK_HY41_SWA_SP_FULL_HEADS="${SPARK_HY41_SWA_SP_FULL_HEADS:-$_DEF_SWA_SP_FULL_HEADS}"
SPARK_HY41_SPARSE_SP_FULL_HEADS="${SPARK_HY41_SPARSE_SP_FULL_HEADS:-$_DEF_SPARSE_SP_FULL_HEADS}"
SPARK_HY41_SPARSE_SP_QUARTER_MIN_M="${SPARK_HY41_SPARSE_SP_QUARTER_MIN_M:-512}"
SPARK_HY41_MOE_SP_LOCAL_LATENT="${SPARK_HY41_MOE_SP_LOCAL_LATENT:-$_DEF_MOE_SP_LOCAL_LATENT}"
SPARK_HY41_MOE_SP_FULL_SHARED="${SPARK_HY41_MOE_SP_FULL_SHARED:-1}"
SPARK_HY41_ASYNC_DIRECT_MESH_RS="${SPARK_HY41_ASYNC_DIRECT_MESH_RS:-$_DEF_ASYNC_DIRECT_MESH_RS}"
SPARK_HY41_ENGRAM_SP_ALL2ALL="${SPARK_HY41_ENGRAM_SP_ALL2ALL:-$_DEF_ENGRAM_SP_ALL2ALL}"
SPARK_HY41_SP_FINAL_TAIL_GATHER="${SPARK_HY41_SP_FINAL_TAIL_GATHER:-$_DEF_SP_FINAL_TAIL_GATHER}"
SPARK_HY41_PREFILL_MOE_MODE="${SPARK_HY41_PREFILL_MOE_MODE:-$_DEF_PREFILL_MOE_MODE}"
SPARK_HY41_PREFILL_PACKED_FP4_MOE="${SPARK_HY41_PREFILL_PACKED_FP4_MOE:-$_DEF_PREFILL_PACKED_FP4_MOE}"
SPARK_HY41_PREFILL_TILELANG_FP4_MOE="${SPARK_HY41_PREFILL_TILELANG_FP4_MOE:-1}"
SPARK_HY41_PREFILL_FP4_MOE_MIN_M="${SPARK_HY41_PREFILL_FP4_MOE_MIN_M:-129}"
SPARK_HY41_MOE_L2_WIN_M="${SPARK_HY41_MOE_L2_WIN_M:-16896}"
SPARK_HY41_MOE_PREFILL_WIN_M="${SPARK_HY41_MOE_PREFILL_WIN_M:-8448}"
SPARK_HY41_FINE_DECODE_GRAPHS="${SPARK_HY41_FINE_DECODE_GRAPHS:-$_DEF_FINE_DECODE_GRAPHS}"
SPARK_HY41_AV_RANDOMIZE_PROFILE="${SPARK_HY41_AV_RANDOMIZE_PROFILE:-1}"
SPARK_HY41_AV_MIN_SURVIVAL="${SPARK_HY41_AV_MIN_SURVIVAL:-$_DEF_AV_MIN_SURVIVAL}"
SPARK_HY41_AV_VERIFY_COST_SCALE="${SPARK_HY41_AV_VERIFY_COST_SCALE:-$_DEF_AV_VERIFY_COST_SCALE}"
SPARK_HY41_AV_MIN_DRAFTS="${SPARK_HY41_AV_MIN_DRAFTS:-0}"
SPARK_HY41_AV_TEMP_BETA="${SPARK_HY41_AV_TEMP_BETA:-$_DEF_AV_TEMP_BETA}"
SPARK_HY41_AV_RESPECT_CUDAGRAPH_CAP="${SPARK_HY41_AV_RESPECT_CUDAGRAPH_CAP:-$_DEF_AV_RESPECT_CG_CAP}"
SPARK_HY41_YTREE="${SPARK_HY41_YTREE:-$_DEF_YTREE}"
SPARK_HY41_YTREE_TAU_SPLIT="${SPARK_HY41_YTREE_TAU_SPLIT:-0.85}"
SPARK_HY41_YTREE_MIN_ALT_UTILITY_T0="${SPARK_HY41_YTREE_MIN_ALT_UTILITY_T0:-0.075}"
SPARK_HY41_YTREE_MIN_ALT_UTILITY_T1="${SPARK_HY41_YTREE_MIN_ALT_UTILITY_T1:-0.105}"
SPARK_HY41_YTREE_TEMP_BETA="${SPARK_HY41_YTREE_TEMP_BETA:-$_DEF_YTREE_TEMP_BETA}"
SPARK_HY41_TARGET_LOCAL_GREEDY="${SPARK_HY41_TARGET_LOCAL_GREEDY:-$_DEF_TARGET_LOCAL_GREEDY}"
SPARK_HY41_TARGET_LOCAL_STOCHASTIC="${SPARK_HY41_TARGET_LOCAL_STOCHASTIC:-$_DEF_TARGET_LOCAL_STOCHASTIC}"
if [ "$PROFILE" = "reference" ]; then
  # PROFILE=reference strictly pins BF16->FP32 target lm_head (official-spec lossless serving)
  SPARK_HY41_TARGET_LM_HEAD_FP8="0"
else
  SPARK_HY41_TARGET_LM_HEAD_FP8="${SPARK_HY41_TARGET_LM_HEAD_FP8:-$_DEF_TARGET_LM_HEAD_FP8}"
fi
SPARK_HY41_TARGET_LM_HEAD_W8A16_MAX_M="${SPARK_HY41_TARGET_LM_HEAD_W8A16_MAX_M:-128}"
SPARK_HY41_COPY_DRAFTER="${SPARK_HY41_COPY_DRAFTER:-$_DEF_COPY_DRAFTER}"
SPARK_HY41_COPY_MIN_MATCH="${SPARK_HY41_COPY_MIN_MATCH:-16}"
SPARK_HY41_COPY_MAX_DRAFTS="${SPARK_HY41_COPY_MAX_DRAFTS:-31}"
SPARK_HY41_COPY_INITIAL_DRAFTS="${SPARK_HY41_COPY_INITIAL_DRAFTS:-8}"
SPARK_HY41_PACK_SWA_STATE_BUCKETS="${SPARK_HY41_PACK_SWA_STATE_BUCKETS:-$_DEF_PACK_SWA_STATE}"
SPARK_HY41_COMPACT_DFLY_BUFFERS="${SPARK_HY41_COMPACT_DFLY_BUFFERS:-$_DEF_COMPACT_DFLY}"
SPARK_HY41_RELEASE_SHARD_PAGECACHE="${SPARK_HY41_RELEASE_SHARD_PAGECACHE:-1}"
SPARK_HY41_MM_ENCODER_CACHE_TOKENS="${SPARK_HY41_MM_ENCODER_CACHE_TOKENS:-4096}"
SPARK_HY41_ROLLING_PREFETCH="${SPARK_HY41_ROLLING_PREFETCH:-1}"
SPARK_HY41_PREFETCH_THREADS="${SPARK_HY41_PREFETCH_THREADS:-4}"
SPARK_HY41_PREFETCH_MAX_SHARD_MB="${SPARK_HY41_PREFETCH_MAX_SHARD_MB:-4096}"
SPARK_HY41_PREFETCH_MIN_HEADROOM_GIB="${SPARK_HY41_PREFETCH_MIN_HEADROOM_GIB:-8.0}"
SPARK_HY41_AV_CURVE_CACHE="${SPARK_HY41_AV_CURVE_CACHE:-1}"
SPARK_HY41_AV_FAST_PROFILE="${SPARK_HY41_AV_FAST_PROFILE:-1}"
SPARK_HY41_AV_PROFILE_MAX_TOKENS="${SPARK_HY41_AV_PROFILE_MAX_TOKENS:-2048}"
SPARK_HY41_AV_PROFILE_GRAPH_REPLAYS="${SPARK_HY41_AV_PROFILE_GRAPH_REPLAYS:-3}"
SPARK_HY41_AV_PROFILE_TAIL_REPLAYS="${SPARK_HY41_AV_PROFILE_TAIL_REPLAYS:-2}"
SPARK_HY41_AV_CACHE_VALIDATE_TOL="${SPARK_HY41_AV_CACHE_VALIDATE_TOL:-0.20}"
SPARK_HY41_SKIP_FIXED_KV_PROFILE_RUN="${SPARK_HY41_SKIP_FIXED_KV_PROFILE_RUN:-0}"
SPARK_HY41_PREFILL_WARMUP="${SPARK_HY41_PREFILL_WARMUP:-1}"
SPARK_HY41_PREFILL_WARMUP_TOKENS="${SPARK_HY41_PREFILL_WARMUP_TOKENS:-2560}"
SPARK_HY41_PREFILL_WARMUP_CTX="${SPARK_HY41_PREFILL_WARMUP_CTX:-2560}"

SPEC_CONFIG="${SPEC_CONFIG-$_DEF_SPEC_CONFIG}"
MEMGUARD_DIR="${MEMGUARD_DIR:-$HOME/.local/libexec/spark-hy41}"
MEMGUARD_ENABLE="${MEMGUARD_ENABLE:-1}"
MEMGUARD_STARTUP_GIB="${MEMGUARD_STARTUP_GIB:-4}"
MEMGUARD_STARTUP_INTERVAL="${MEMGUARD_STARTUP_INTERVAL:-0.25}"
MEMGUARD_STARTUP_WAIT="${MEMGUARD_STARTUP_WAIT:-180}"
MEMGUARD_STEADY_GIB="${MEMGUARD_STEADY_GIB:-3}"
MEMGUARD_STEADY_INTERVAL="${MEMGUARD_STEADY_INTERVAL:-2}"
MEMGUARD_WARN_GIB="${MEMGUARD_WARN_GIB:-0}"
WAIT_HEALTH_SECONDS="${WAIT_HEALTH_SECONDS:-600}"
WAIT_HEALTH_POLL_INTERVAL="${WAIT_HEALTH_POLL_INTERVAL:-0.5}"
# auto: drop page cache when MemFree < DEFRAG_DROP_CACHES_BELOW_GIB (prevents GB10 UMA prefill reclaim stalls) and compact memory; 1: force drop_caches=3; 0: skip
DEFRAG_BEFORE_START="${DEFRAG_BEFORE_START:-auto}"
DEFRAG_DROP_CACHES_BELOW_GIB="${DEFRAG_DROP_CACHES_BELOW_GIB:-116}"

# SparkNet v0.9.4 Zero-SM DirectMesh + RoCE-only defaults (saves ~3.4 GiB/rank UMA & avoids GB10 PyNCCL cuMem Xid 43)
VLLM_DISABLE_PYNCCL="${VLLM_DISABLE_PYNCCL:-1}"
VLLM_ROCE_ALLREDUCE="${VLLM_ROCE_ALLREDUCE:-1}"
VLLM_ROCE_CPU_AFFINITY="${VLLM_ROCE_CPU_AFFINITY:-1}"
VLLM_SHARE_PYNCCL_COMMS="${VLLM_SHARE_PYNCCL_COMMS:-1}"
SPARKNET_ROCE_HCA="${SPARKNET_ROCE_HCA:-rocep1s0f0,roceP2p1s0f0}"
SPARKNET_ROCE_TOPOLOGY="${SPARKNET_ROCE_TOPOLOGY:-direct}"
SPARKNET_ROCE_PROXY_CPU="${SPARKNET_ROCE_PROXY_CPU:-fast}"
SPARKNET_ROCE_MESH_WORKER_CPU="${SPARKNET_ROCE_MESH_WORKER_CPU:-fast}"
SPARKNET_ROCE_DIRECT_MESH_MB="${SPARKNET_ROCE_DIRECT_MESH_MB:-640}"
# 4 MiB covers all FULL CUDA Graph collectives (<=64 x 15360 BF16 = 1.875 MiB); >4 MiB eager prefill routes to Zero-SM DirectMesh (-360 MiB/rank UMA)
SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES="${SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES:-4194304}"
SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES="${SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES:-4194304}"
# 16 MiB covers DFly2.1 draft lm_head all-gather up to M=64 ([64, 60416] FP32 = 14.75 MiB) inside FULL CUDA Graph
SPARKNET_ROCE_ALLGATHER_MAX_BYTES="${SPARKNET_ROCE_ALLGATHER_MAX_BYTES:-16777216}"
SPARKNET_ROCE_MAX_COLLECTIVE_BYTES="${SPARKNET_ROCE_MAX_COLLECTIVE_BYTES:-268435456}"
SPARKNET_ROCE_HOST_WAKE="${SPARKNET_ROCE_HOST_WAKE:-0}"
SPARKNET_ROCE_IDLE_SPIN_MS="${SPARKNET_ROCE_IDLE_SPIN_MS:-25}"
SPARKNET_ROCE_PREFILL_POLL_BUSY="${SPARKNET_ROCE_PREFILL_POLL_BUSY:-1}"
SPARKNET_ROCE_TIMEOUT_MS="${SPARKNET_ROCE_TIMEOUT_MS:-60000}"
SPARKNET_MULTI_CTA="${SPARKNET_MULTI_CTA:-0}"
VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS="${VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS:-trtllm_fp8_per_tensor_scale_moe,trtllm_fp8_block_scale_moe}"

# GB10 UMA KV pool cap (Wave 9..13: Unified PTPC FP8 + Compact DFly topk/snapshots + 4 MiB OneShot + Per-Shard FADV_DONTNEED + 2.08 GiB SWA-64h/shared peer shards + 8448-row MoE window = ~89.2 GiB/rank non-KV delta; SWA state-bucket packing cuts 1M context to 8.49 GiB/rank)
# Note: Do NOT set max_split_size_mb in PYTORCH_CUDA_ALLOC_CONF on GB10 UMA; forbidding >=256 MiB block splits balloons CUDACachingAllocator across size regimes.
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-garbage_collection_threshold:0.80}"
KV_CACHE_MAX_BYTES="${KV_CACHE_MAX_BYTES:-16642998272}"   # 15.50 GiB (~1.91M tokens = 1.82x 1M context, 0-swap post-128K MemAvailable >=9.5 GiB)
HY41_NON_KV_RSS_GIB="${HY41_NON_KV_RSS_GIB:-90.0}"
MIN_STEADY_HEADROOM_GIB="${MIN_STEADY_HEADROOM_GIB:-7.2}"
COLD_JIT_KV_RESERVE_BYTES="${COLD_JIT_KV_RESERVE_BYTES:-536870912}" # 0.50 GiB cold TileLang JIT margin
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.89}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16896}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_CUDAGRAPH_SIZE="${MAX_CUDAGRAPH_SIZE:-64}"
CUDAGRAPH_CAPTURE_SIZES="${CUDAGRAPH_CAPTURE_SIZES:-[1,2,3,4,5,6,7,8,10,12,14,16,20,24,28,32,40,48,56,64]}"
DISABLE_FI_AUTOTUNE="${DISABLE_FI_AUTOTUNE:-1}"
KERNEL_CONFIG="${KERNEL_CONFIG-$_DEF_KERNEL_CONFIG}"
QUANT_CONFIG="${QUANT_CONFIG-$_DEF_QUANT_CONFIG}"
[ "$KERNEL_CONFIG" = "none" ] && KERNEL_CONFIG=""
[ "$QUANT_CONFIG" = "none" ] && QUANT_CONFIG=""
LIMIT_MM_IMAGES="${LIMIT_MM_IMAGES:-16}"
# Pure TP=2 (ENABLE_EXPERT_PARALLEL=0) preserves LatentUpProjection addmm_ into shared_experts
# and fuses TP reduction + sandwich RMSNorm into a single fused_allreduce_rms_norm (0 AllToAll).
ENABLE_EXPERT_PARALLEL="${ENABLE_EXPERT_PARALLEL:-0}"

env_args=(
  -e VLLM_USE_DEEP_GEMM=1
  -e MAX_JOBS=8
  -e MALLOC_ARENA_MAX=2
  -e MALLOC_MMAP_THRESHOLD_=131072
  -e MALLOC_TRIM_THRESHOLD_=131072
  -e "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF}"
  -e "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=${VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS}"
  -e TILELANG_CACHE_DIR=/root/.cache/tilelang
  -e TRITON_CACHE_DIR=/root/.cache/triton
  -e CUDA_CACHE_PATH=/root/.cache/nv/ComputeCache
  -e "SPARK_HY41_NVFP4_MOE_MODE=${SPARK_HY41_NVFP4_MOE_MODE}"
  -e "SPARK_HY41_BF16_ROUTER_GEMM=${SPARK_HY41_BF16_ROUTER_GEMM}"
  -e "SPARK_HY41_DFLY_ONLOAD_FP8=${SPARK_HY41_DFLY_ONLOAD_FP8}"
  -e "SPARK_HY41_DFLY_LM_HEAD_FP8=${SPARK_HY41_DFLY_LM_HEAD_FP8}"
  -e "SPARK_HY41_DFLY_LOCAL_ARGMAX=${SPARK_HY41_DFLY_LOCAL_ARGMAX}"
  -e "SPARK_HY41_DFLY_TOPK_PROB=${SPARK_HY41_DFLY_TOPK_PROB}"
  -e "SPARK_HY41_DFLY_TEMP_SCALE=${SPARK_HY41_DFLY_TEMP_SCALE}"
  -e "SPARK_HY41_DFLY_FUSED_LC=${SPARK_HY41_DFLY_FUSED_LC}"
  -e "SPARK_HY41_DFLY_SURVIVAL_GATE=${SPARK_HY41_DFLY_SURVIVAL_GATE}"
  -e "SPARK_HY41_DFLY_SURVIVAL_MIN_KEEP=${SPARK_HY41_DFLY_SURVIVAL_MIN_KEEP}"
  -e "SPARK_HY41_DFLY_FUSED_OUT_PROJ_MAX_B=${SPARK_HY41_DFLY_FUSED_OUT_PROJ_MAX_B}"
  -e "SPARK_HY41_DFLY_L2_PERSIST=${SPARK_HY41_DFLY_L2_PERSIST}"
  -e "SPARK_HY41_LATENT_UP_COMMUTATIVE=${SPARK_HY41_LATENT_UP_COMMUTATIVE}"
  -e "SPARK_HY41_MLA_BMM_FP8=${SPARK_HY41_MLA_BMM_FP8}"
  -e "SPARK_HY41_MLA_BMM_W8A16_MAX_M=${SPARK_HY41_MLA_BMM_W8A16_MAX_M}"
  -e "SPARK_HY41_UNIFIED_PTPC_FP8=${SPARK_HY41_UNIFIED_PTPC_FP8}"
  -e "SPARK_HY41_PTPC_DECODE_PAIR=${SPARK_HY41_PTPC_DECODE_PAIR}"
  -e "SPARK_HY41_PTPC_GATED_O_PROJ=${SPARK_HY41_PTPC_GATED_O_PROJ}"
  -e "SPARK_HY41_W8A16_PTPC_DEQUANT_MIN_M=${SPARK_HY41_W8A16_PTPC_DEQUANT_MIN_M}"
  -e "SPARK_HY41_ENGRAM_ONLOAD_FP8=${SPARK_HY41_ENGRAM_ONLOAD_FP8}"
  -e "SPARK_HY41_INPLACE_MQA_Q_CAT=${SPARK_HY41_INPLACE_MQA_Q_CAT}"
  -e "SPARK_HY41_PF_DISCARD_L2=${SPARK_HY41_PF_DISCARD_L2}"
  -e "SPARK_HY41_PROMPT_LOGPROB_CHUNK=${SPARK_HY41_PROMPT_LOGPROB_CHUNK}"
  -e "SPARK_HY41_SM121_MLA_EXTEND=${SPARK_HY41_SM121_MLA_EXTEND}"
  -e "SPARK_HY41_SM121_MLA_SWA_MIN_ROWS=${SPARK_HY41_SM121_MLA_SWA_MIN_ROWS}"
  -e "SPARK_HY41_SM121_MLA_SPARSE_MIN_ROWS=${SPARK_HY41_SM121_MLA_SPARSE_MIN_ROWS}"
  -e "SPARK_HY41_SM121_ONESHOT_NORM=${SPARK_HY41_SM121_ONESHOT_NORM}"
  -e "SPARK_HY41_SM121_ONESHOT_IHC_FUSED=${SPARK_HY41_SM121_ONESHOT_IHC_FUSED}"
  -e "SPARK_HY41_SM121_ROCE_SPLIT_PREFILL=${SPARK_HY41_SM121_ROCE_SPLIT_PREFILL}"
  -e "SPARK_HY41_SM121_ROCE_SPLIT_MIN_ROWS=${SPARK_HY41_SM121_ROCE_SPLIT_MIN_ROWS}"
  -e "SPARK_HY41_SM121_ROUTER_TOPK=${SPARK_HY41_SM121_ROUTER_TOPK}"
  -e "SPARK_HY41_SM121_FUSED_ROUTER=${SPARK_HY41_SM121_FUSED_ROUTER}"
  -e "SPARK_HY41_SM121_GATE_MUL=${SPARK_HY41_SM121_GATE_MUL}"
  -e "SPARK_HY41_SM121_ENGRAM=${SPARK_HY41_SM121_ENGRAM}"
  -e "SPARK_HY41_SM121_ENGRAM_CARRY=${SPARK_HY41_SM121_ENGRAM_CARRY}"
  -e "SPARK_HY41_SM121_ENGRAM_PREFETCH=${SPARK_HY41_SM121_ENGRAM_PREFETCH}"
  -e "SPARK_HY41_SM121_MOE_SWIGLU=${SPARK_HY41_SM121_MOE_SWIGLU}"
  -e "SPARK_HY41_SM121_IHC_BOUNDARY=${SPARK_HY41_SM121_IHC_BOUNDARY}"
  -e "SPARK_HY41_SM121_IHC_INPLACE=${SPARK_HY41_SM121_IHC_INPLACE}"
  -e "SPARK_HY41_SM121_IHC_MIN_ROWS=${SPARK_HY41_SM121_IHC_MIN_ROWS}"
  -e "SPARK_HY41_SM121_W8A16_BLOCK=${SPARK_HY41_SM121_W8A16_BLOCK}"
  -e "SPARK_HY41_SM121_W8A16_MAX_M=${SPARK_HY41_SM121_W8A16_MAX_M}"
  -e "SPARK_HY41_SM121_MROPE_NORM=${SPARK_HY41_SM121_MROPE_NORM}"
  -e "SPARK_HY41_SM121_MOE_MUL_SUM=${SPARK_HY41_SM121_MOE_MUL_SUM}"
  -e "SPARK_HY41_SM121_MOE_MUL_SUM_MAX_M=${SPARK_HY41_SM121_MOE_MUL_SUM_MAX_M}"
  -e "SPARK_HY41_SM121_SWA_MHA_PREFILL=${SPARK_HY41_SM121_SWA_MHA_PREFILL}"
  -e "SPARK_HY41_SM121_SWA_MHA_MIN_M=${SPARK_HY41_SM121_SWA_MHA_MIN_M}"
  -e "SPARK_HY41_SM121_SPARSE_MHA_PREFILL=${SPARK_HY41_SM121_SPARSE_MHA_PREFILL}"
  -e "SPARK_HY41_SM121_SPARSE_MHA_MAX_SEQ_LEN=${SPARK_HY41_SM121_SPARSE_MHA_MAX_SEQ_LEN}"
  -e "SPARK_HY41_PREFILL_DENSE_W8A8=${SPARK_HY41_PREFILL_DENSE_W8A8}"
  -e "SPARK_HY41_PREFILL_W8A8_MIN_M=${SPARK_HY41_PREFILL_W8A8_MIN_M}"
  -e "SPARK_HY41_PREFILL_W8A8_SUBCHUNK_M=${SPARK_HY41_PREFILL_W8A8_SUBCHUNK_M}"
  -e "SPARK_HY41_PREFILL_SP=${SPARK_HY41_PREFILL_SP}"
  -e "SPARK_HY41_PREFILL_SP_MIN_M=${SPARK_HY41_PREFILL_SP_MIN_M}"
  -e "SPARK_HY41_SWA_SP_FULL_HEADS=${SPARK_HY41_SWA_SP_FULL_HEADS}"
  -e "SPARK_HY41_SPARSE_SP_FULL_HEADS=${SPARK_HY41_SPARSE_SP_FULL_HEADS}"
  -e "SPARK_HY41_SPARSE_SP_QUARTER_MIN_M=${SPARK_HY41_SPARSE_SP_QUARTER_MIN_M}"
  -e "SPARK_HY41_MOE_SP_LOCAL_LATENT=${SPARK_HY41_MOE_SP_LOCAL_LATENT}"
  -e "SPARK_HY41_MOE_SP_FULL_SHARED=${SPARK_HY41_MOE_SP_FULL_SHARED}"
  -e "SPARK_HY41_ASYNC_DIRECT_MESH_RS=${SPARK_HY41_ASYNC_DIRECT_MESH_RS}"
  -e "SPARK_HY41_ENGRAM_SP_ALL2ALL=${SPARK_HY41_ENGRAM_SP_ALL2ALL}"
  -e "SPARK_HY41_SP_FINAL_TAIL_GATHER=${SPARK_HY41_SP_FINAL_TAIL_GATHER}"
  -e "SPARK_HY41_PREFILL_MOE_MODE=${SPARK_HY41_PREFILL_MOE_MODE}"
  -e "SPARK_HY41_PREFILL_PACKED_FP4_MOE=${SPARK_HY41_PREFILL_PACKED_FP4_MOE}"
  -e "SPARK_HY41_PREFILL_TILELANG_FP4_MOE=${SPARK_HY41_PREFILL_TILELANG_FP4_MOE}"
  -e "SPARK_HY41_PREFILL_FP4_MOE_MIN_M=${SPARK_HY41_PREFILL_FP4_MOE_MIN_M}"
  -e "SPARK_HY41_MOE_L2_WIN_M=${SPARK_HY41_MOE_L2_WIN_M}"
  -e "SPARK_HY41_MOE_PREFILL_WIN_M=${SPARK_HY41_MOE_PREFILL_WIN_M}"
  -e "SPARK_HY41_FINE_DECODE_GRAPHS=${SPARK_HY41_FINE_DECODE_GRAPHS}"
  -e "SPARK_HY41_AV_RANDOMIZE_PROFILE=${SPARK_HY41_AV_RANDOMIZE_PROFILE}"
  -e "SPARK_HY41_AV_MIN_SURVIVAL=${SPARK_HY41_AV_MIN_SURVIVAL}"
  -e "SPARK_HY41_AV_VERIFY_COST_SCALE=${SPARK_HY41_AV_VERIFY_COST_SCALE}"
  -e "SPARK_HY41_AV_MIN_DRAFTS=${SPARK_HY41_AV_MIN_DRAFTS}"
  -e "SPARK_HY41_AV_TEMP_BETA=${SPARK_HY41_AV_TEMP_BETA}"
  -e "SPARK_HY41_AV_RESPECT_CUDAGRAPH_CAP=${SPARK_HY41_AV_RESPECT_CUDAGRAPH_CAP}"
  -e "SPARK_HY41_YTREE=${SPARK_HY41_YTREE}"
  -e "SPARK_HY41_YTREE_TAU_SPLIT=${SPARK_HY41_YTREE_TAU_SPLIT}"
  -e "SPARK_HY41_YTREE_MIN_ALT_UTILITY_T0=${SPARK_HY41_YTREE_MIN_ALT_UTILITY_T0}"
  -e "SPARK_HY41_YTREE_MIN_ALT_UTILITY_T1=${SPARK_HY41_YTREE_MIN_ALT_UTILITY_T1}"
  -e "SPARK_HY41_YTREE_TEMP_BETA=${SPARK_HY41_YTREE_TEMP_BETA}"
  -e "SPARK_HY41_TARGET_LOCAL_GREEDY=${SPARK_HY41_TARGET_LOCAL_GREEDY}"
  -e "SPARK_HY41_TARGET_LOCAL_STOCHASTIC=${SPARK_HY41_TARGET_LOCAL_STOCHASTIC}"
  -e "SPARK_HY41_TARGET_LM_HEAD_FP8=${SPARK_HY41_TARGET_LM_HEAD_FP8}"
  -e "SPARK_HY41_TARGET_LM_HEAD_W8A16_MAX_M=${SPARK_HY41_TARGET_LM_HEAD_W8A16_MAX_M}"
  -e "SPARK_HY41_COPY_DRAFTER=${SPARK_HY41_COPY_DRAFTER}"
  -e "SPARK_HY41_COPY_MIN_MATCH=${SPARK_HY41_COPY_MIN_MATCH}"
  -e "SPARK_HY41_COPY_MAX_DRAFTS=${SPARK_HY41_COPY_MAX_DRAFTS}"
  -e "SPARK_HY41_COPY_INITIAL_DRAFTS=${SPARK_HY41_COPY_INITIAL_DRAFTS}"
  -e "SPARK_HY41_PACK_SWA_STATE_BUCKETS=${SPARK_HY41_PACK_SWA_STATE_BUCKETS}"
  -e "SPARK_HY41_COMPACT_DFLY_BUFFERS=${SPARK_HY41_COMPACT_DFLY_BUFFERS}"
  -e "SPARK_HY41_RELEASE_SHARD_PAGECACHE=${SPARK_HY41_RELEASE_SHARD_PAGECACHE}"
  -e "SPARK_HY41_MM_ENCODER_CACHE_TOKENS=${SPARK_HY41_MM_ENCODER_CACHE_TOKENS}"
  -e "SPARK_HY41_ROLLING_PREFETCH=${SPARK_HY41_ROLLING_PREFETCH}"
  -e "SPARK_HY41_PREFETCH_THREADS=${SPARK_HY41_PREFETCH_THREADS}"
  -e "SPARK_HY41_PREFETCH_MAX_SHARD_MB=${SPARK_HY41_PREFETCH_MAX_SHARD_MB}"
  -e "SPARK_HY41_PREFETCH_MIN_HEADROOM_GIB=${SPARK_HY41_PREFETCH_MIN_HEADROOM_GIB}"
  -e "SPARK_HY41_AV_CURVE_CACHE=${SPARK_HY41_AV_CURVE_CACHE}"
  -e "SPARK_HY41_AV_FAST_PROFILE=${SPARK_HY41_AV_FAST_PROFILE}"
  -e "SPARK_HY41_AV_PROFILE_MAX_TOKENS=${SPARK_HY41_AV_PROFILE_MAX_TOKENS}"
  -e "SPARK_HY41_AV_PROFILE_GRAPH_REPLAYS=${SPARK_HY41_AV_PROFILE_GRAPH_REPLAYS}"
  -e "SPARK_HY41_AV_PROFILE_TAIL_REPLAYS=${SPARK_HY41_AV_PROFILE_TAIL_REPLAYS}"
  -e "SPARK_HY41_AV_CACHE_VALIDATE_TOL=${SPARK_HY41_AV_CACHE_VALIDATE_TOL}"
  -e "SPARK_HY41_SKIP_FIXED_KV_PROFILE_RUN=${SPARK_HY41_SKIP_FIXED_KV_PROFILE_RUN}"
  -e "SPARK_HY41_PREFILL_WARMUP=${SPARK_HY41_PREFILL_WARMUP}"
  -e "SPARK_HY41_PREFILL_WARMUP_TOKENS=${SPARK_HY41_PREFILL_WARMUP_TOKENS}"
  -e "SPARK_HY41_PREFILL_WARMUP_CTX=${SPARK_HY41_PREFILL_WARMUP_CTX}"
  -e "VLLM_DISABLE_PYNCCL=${VLLM_DISABLE_PYNCCL}"
  -e "VLLM_ROCE_ALLREDUCE=${VLLM_ROCE_ALLREDUCE}"
  -e "VLLM_ROCE_CPU_AFFINITY=${VLLM_ROCE_CPU_AFFINITY}"
  -e "VLLM_SHARE_PYNCCL_COMMS=${VLLM_SHARE_PYNCCL_COMMS}"
  -e "SPARKNET_ROCE_HCA=${SPARKNET_ROCE_HCA}"
  -e "SPARKNET_ROCE_TOPOLOGY=${SPARKNET_ROCE_TOPOLOGY}"
  -e "SPARKNET_ROCE_PROXY_CPU=${SPARKNET_ROCE_PROXY_CPU}"
  -e "SPARKNET_ROCE_MESH_WORKER_CPU=${SPARKNET_ROCE_MESH_WORKER_CPU}"
  -e "SPARKNET_ROCE_DIRECT_MESH_MB=${SPARKNET_ROCE_DIRECT_MESH_MB}"
  -e "SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES=${SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES}"
  -e "SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=${SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES}"
  -e "SPARKNET_ROCE_ALLGATHER_MAX_BYTES=${SPARKNET_ROCE_ALLGATHER_MAX_BYTES}"
  -e "SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=${SPARKNET_ROCE_MAX_COLLECTIVE_BYTES}"
  -e "SPARKNET_ROCE_HOST_WAKE=${SPARKNET_ROCE_HOST_WAKE}"
  -e "SPARKNET_ROCE_IDLE_SPIN_MS=${SPARKNET_ROCE_IDLE_SPIN_MS}"
  -e "SPARKNET_ROCE_PREFILL_POLL_BUSY=${SPARKNET_ROCE_PREFILL_POLL_BUSY}"
  -e "SPARKNET_ROCE_TIMEOUT_MS=${SPARKNET_ROCE_TIMEOUT_MS}"
  -e "SPARKNET_MULTI_CTA=${SPARKNET_MULTI_CTA}"
  -e NCCL_NET=IB -e NCCL_NET_PLUGIN=none -e NCCL_IB_DISABLE=0
  -e NCCL_IB_HCA==rocep1s0f0,roceP2p1s0f0 -e NCCL_IB_MERGE_NICS=1
  -e NCCL_IB_GID_INDEX=3 -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_IB_ADDR_FAMILY=AF_INET
  -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_CROSS_NIC=1
  -e NCCL_SOCKET_IFNAME=enp1s0f0np0 -e GLOO_SOCKET_IFNAME=enp1s0f0np0 -e TP_SOCKET_IFNAME=enp1s0f0np0
  -e NCCL_P2P_DISABLE=1 -e NCCL_SHM_DISABLE=1 -e NCCL_NVLS_ENABLE=0 -e NCCL_MNNVL_ENABLE=0
  -e NCCL_CUMEM_ENABLE=0 -e NCCL_CUMEM_HOST_ENABLE=0 -e NCCL_IGNORE_CPU_AFFINITY=1
  -e NCCL_DEBUG=WARN -e NCCL_DEBUG_SUBSYS=INIT
)
for kv in ${EXTRA_ENV:-}; do env_args+=(-e "$kv"); done

run_args=(
  --network=host --ipc=host --gpus=all --device=/dev/infiniband:/dev/infiniband:rwm
  --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 --ulimit=stack=67108864:67108864 --shm-size=16g
  --security-opt=seccomp=unconfined --cpuset-cpus=5-19
  -v "$MODEL:/models/hy41:ro" -v "$CACHE_DIR:/root/.cache"
  -v "$CACHE_DIR/humming:/root/.humming" -v "$CACHE_DIR/dj:/root/.dj" -v "$CACHE_DIR/tilelang_home:/root/.tilelang"
)
if [ -n "${WEIGHTLESS_STEER_PATH:-}" ]; then
  run_args+=(-v "$WEIGHTLESS_STEER_PATH:/models/hy41-glp.gguf:ro")
  env_args+=(
    -e "WEIGHTLESS_STEER_PATH=/models/hy41-glp.gguf"
    -e "WEIGHTLESS_STEER_MODEL=${WEIGHTLESS_STEER_MODEL}"
  )
  [ -n "${WEIGHTLESS_STEER_ALPHA:-}" ] && env_args+=(-e "WEIGHTLESS_STEER_ALPHA=${WEIGHTLESS_STEER_ALPHA}")
  [ -n "${WEIGHTLESS_STEER_GENERATION_DEFAULTS:-}" ] && env_args+=(-e "WEIGHTLESS_STEER_GENERATION_DEFAULTS=${WEIGHTLESS_STEER_GENERATION_DEFAULTS}")
fi
if [ -n "${DFLY_OVERRIDE_PATH:-}" ]; then
  run_args+=(-v "$DFLY_OVERRIDE_PATH:/models/hy41-dfly-override.safetensors:ro")
  env_args+=(
    -e "SPARK_HY41_DFLY_WEIGHTS_OVERRIDE=/models/hy41-dfly-override.safetensors"
    -e "SPARK_HY41_DFLY_OVERRIDE_STRICT=${SPARK_HY41_DFLY_OVERRIDE_STRICT}"
  )
fi
for m in ${EXTRA_MOUNTS:-}; do run_args+=(-v "$m"); done

read -r -a _served_model_names <<<"$SERVED_MODEL_NAME"
if [ -n "${WEIGHTLESS_STEER_PATH:-}" ] && [ -n "${WEIGHTLESS_STEER_MODEL:-}" ]; then
  _has_steered=0
  for _m in "${_served_model_names[@]}"; do
    [ "$_m" = "$WEIGHTLESS_STEER_MODEL" ] && _has_steered=1
  done
  [ "$_has_steered" = "0" ] && _served_model_names+=("$WEIGHTLESS_STEER_MODEL")
fi

if [ -n "${CUDAGRAPH_CAPTURE_SIZES:-}" ]; then
  _COMPILATION_CFG="{\"max_cudagraph_capture_size\":${MAX_CUDAGRAPH_SIZE},\"cudagraph_capture_sizes\":${CUDAGRAPH_CAPTURE_SIZES}}"
else
  _COMPILATION_CFG="{\"max_cudagraph_capture_size\":${MAX_CUDAGRAPH_SIZE}}"
fi

# NOTE: FlashSM120SparseBackend + HYV4DFlySpeculator strictly require packed fp8_ds_mla KV layout!
serve=(
  /models/hy41 --served-model-name "${_served_model_names[@]}" --host "$API_HOST" --port "$API_PORT"
  --tensor-parallel-size 2 --nnodes 2 --master-addr "$MASTER" --master-port 29501
  --kv-cache-dtype fp8_ds_mla --no-disable-hybrid-kv-cache-manager --enable-prefix-caching
  --async-scheduling --enable-prompt-tokens-details --mm-processor-cache-gb 0
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" --gpu-memory-utilization "$GPU_MEM_UTIL"
  --limit-mm-per-prompt "{\"image\":${LIMIT_MM_IMAGES},\"video\":0}"
  --compilation-config "$_COMPILATION_CFG"
  --reasoning-parser hy_v4 --tool-call-parser hy_v4 --enable-auto-tool-choice
  --engram-config '{"cpu_offload":false}'
)
if [ "$DISABLE_FI_AUTOTUNE" = "1" ]; then
  serve+=(--disable-flashinfer-autotune)
fi
if [ -n "$KERNEL_CONFIG" ]; then
  serve+=(--kernel-config "$KERNEL_CONFIG")
fi
if [ -n "$QUANT_CONFIG" ]; then
  serve+=(--quantization-config "$QUANT_CONFIG")
fi
if [ "$ENABLE_EXPERT_PARALLEL" = "1" ]; then
  serve+=(--enable-expert-parallel)
fi
if [ -n "$SPARK_HY41_MOE_BACKEND" ]; then
  serve+=(--moe-backend "$SPARK_HY41_MOE_BACKEND")
fi
if [ "${NO_SPEC:-0}" != "1" ] && [ -n "$SPEC_CONFIG" ]; then
  serve+=(--speculative-config "$SPEC_CONFIG")
fi

q() { printf '%q ' "$@"; }

sync_memguard() {
  local pids=()
  for node in "$HEAD" "$WORKER"; do
    (
      tar -C "$ROOT/scripts" -cf - memguard.sh memguard-start.sh \
        | ssh "$node" "mkdir -p \"$MEMGUARD_DIR\" && tar -xf - -C \"$MEMGUARD_DIR\" && chmod 755 \"$MEMGUARD_DIR/memguard.sh\" \"$MEMGUARD_DIR/memguard-start.sh\""
    ) &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
}

arm_memguard() {
  local node="$1" phase="$2" mode="$3"
  local gib interval wait_s warn_gib=0
  if [ "$phase" = "startup" ]; then
    gib="$MEMGUARD_STARTUP_GIB"
    interval="$MEMGUARD_STARTUP_INTERVAL"
    wait_s="$MEMGUARD_STARTUP_WAIT"
  else
    gib="$MEMGUARD_STEADY_GIB"
    interval="$MEMGUARD_STEADY_INTERVAL"
    wait_s="0"
    warn_gib="$MEMGUARD_WARN_GIB"
  fi
  ssh "$node" "\"$MEMGUARD_DIR/memguard-start.sh\" $(printf '%q ' "$NAME" "$phase" "$gib" "$interval" "$wait_s" "$mode" "$warn_gib")"
}

stop_memguard() {
  local node="$1"
  ssh "$node" "sudo -n systemctl stop ${NAME}-memguard.service >/dev/null 2>&1 || true; sudo -n systemctl reset-failed ${NAME}-memguard.service >/dev/null 2>&1 || true"
}

probe_health_code() {
  local local_host="$API_HOST"
  if [ "$local_host" = "0.0.0.0" ] || [ "$local_host" = "::" ]; then
    local_host="127.0.0.1"
  fi
  local code=""
  code="$(curl -s -m 2 -o /dev/null -w '%{http_code}' "http://${local_host}:${API_PORT}/health" 2>/dev/null || true)"
  if [ "$code" = "200" ]; then
    printf '%s' "$code"
    return 0
  fi
  code="$(ssh "$HEAD" "curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:${API_PORT}/health 2>/dev/null || true")"
  printf '%s' "$code"
  [ "$code" = "200" ]
}

wait_for_health() {
  local deadline=$((SECONDS + WAIT_HEALTH_SECONDS))
  local tick=0
  while ((SECONDS < deadline)); do
    if probe_health_code >/dev/null; then
      echo "API healthy at http://${API_HOST}:${API_PORT}/health (profile=${PROFILE}, moe=${SPARK_HY41_NVFP4_MOE_MODE}${SPARK_HY41_MOE_BACKEND:+/${SPARK_HY41_MOE_BACKEND}}, pf_moe=${SPARK_HY41_PREFILL_MOE_MODE}, swa_mha=${SPARK_HY41_SM121_SWA_MHA_PREFILL}, w8a8=${SPARK_HY41_PREFILL_DENSE_W8A8}, mla_ext=${SPARK_HY41_SM121_MLA_EXTEND}, sp=${SPARK_HY41_PREFILL_SP}, sparse_sp=${SPARK_HY41_SPARSE_SP_FULL_HEADS}, sub_m=${SPARK_HY41_PREFILL_W8A8_SUBCHUNK_M}, ytree=${SPARK_HY41_YTREE}, topk_prob=${SPARK_HY41_DFLY_TOPK_PROB}, local_stoch=${SPARK_HY41_TARGET_LOCAL_STOCHASTIC}, lm_fp8=${SPARK_HY41_TARGET_LM_HEAD_FP8}, copy=${SPARK_HY41_COPY_DRAFTER}, oneshot_norm=${SPARK_HY41_SM121_ONESHOT_NORM}, rtopk=${SPARK_HY41_SM121_ROUTER_TOPK}, dfly_fp8=${SPARK_HY41_DFLY_ONLOAD_FP8})"
      return 0
    fi
    if ((tick % 5 == 0)); then
      for node in "$HEAD" "$WORKER"; do
        local running
        running="$(ssh "$node" "docker inspect --format '{{.State.Running}}' $NAME 2>/dev/null || true")"
        if [ "$running" != "true" ]; then
          echo "$node: container $NAME stopped before becoming healthy" >&2
          for n in "$HEAD" "$WORKER"; do stop_memguard "$n"; done
          ssh "$node" "docker logs --tail 60 $NAME 2>&1 | grep -v VLLM_API_KEY || true" >&2
          ssh "$node" "journalctl -t spark-memguard -n 10 --no-pager 2>/dev/null || true" >&2
          return 1
        fi
      done
    fi
    tick=$((tick + 1))
    sleep "$WAIT_HEALTH_POLL_INTERVAL"
  done
  echo "Timed out after ${WAIT_HEALTH_SECONDS}s waiting for API health" >&2
  return 1
}

case "${1:-}" in
  up)
    shift
    if [ $# -ge 1 ] && [[ "$1" != --* ]]; then
      image="$1"
      shift
    else
      image="$DEFAULT_IMAGE"
    fi
    prep_pids=()
    for node in "$WORKER" "$HEAD"; do
      (
        steer_chk="true"
        if [ -n "${WEIGHTLESS_STEER_PATH:-}" ]; then
          steer_chk="test -f $(printf '%q' "$WEIGHTLESS_STEER_PATH")"
        fi
        dfly_ov_chk="true"
        if [ -n "${DFLY_OVERRIDE_PATH:-}" ]; then
          dfly_ov_chk="test -f $(printf '%q' "$DFLY_OVERRIDE_PATH")"
        fi
        ssh "$node" "
          set -e
          docker image inspect $(printf '%q' "$image") >/dev/null
          test -f $(printf '%q' "$MODEL/config.json")
          $steer_chk
          $dfly_ov_chk
          sudo -n systemctl stop ${NAME}-memguard.service >/dev/null 2>&1 || true
          sudo -n systemctl reset-failed ${NAME}-memguard.service >/dev/null 2>&1 || true
          sudo -n mkdir -p $(q "$CACHE_DIR/humming" "$CACHE_DIR/dj" "$CACHE_DIR/tilelang_home" "$CACHE_DIR/hy41_av_curves")
          docker rm -f $(printf '%q' "$NAME") >/dev/null 2>&1 || true
          sudo -n rm -f /dev/shm/psm_* /dev/shm/sem.mp-* 2>/dev/null || true
          sudo -n sysctl -qw vm.swappiness=1 >/dev/null 2>&1 || true
          if [ $(printf '%q' "$DEFRAG_BEFORE_START") = '1' ]; then
            sudo -n sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null && echo 1 | sudo -n tee /proc/sys/vm/compact_memory >/dev/null
          elif [ $(printf '%q' "$DEFRAG_BEFORE_START") = 'auto' ]; then
            free_kb=\$(awk '/^MemFree:/ {print \$2}' /proc/meminfo)
            min_kb=\$(( ${DEFRAG_DROP_CACHES_BELOW_GIB} * 1048576 ))
            if [ \"\${free_kb:-0}\" -lt \"\$min_kb\" ]; then
              sudo -n sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null
            fi
            echo 1 | sudo -n tee /proc/sys/vm/compact_memory >/dev/null || true
          fi
        " || { echo "$node: pre-flight check or cleanup failed ($image / $MODEL)" >&2; exit 1; }
      ) &
      prep_pids+=("$!")
    done
    for pid in "${prep_pids[@]}"; do
      wait "$pid" || exit 1
    done

    eff_cap_bytes="$KV_CACHE_MAX_BYTES"
    if [ "$eff_cap_bytes" -gt 0 ] && [ "$COLD_JIT_KV_RESERVE_BYTES" -gt 0 ]; then
      head_cubins="$(ssh -o LogLevel=ERROR "$HEAD" "find \"$CACHE_DIR\" -name '*.cubin' 2>/dev/null | head -n 4 | grep -c '\\.cubin\$' || true" 2>/dev/null || echo 0)"
      worker_cubins="$(ssh -o LogLevel=ERROR "$WORKER" "find \"$CACHE_DIR\" -name '*.cubin' 2>/dev/null | head -n 4 | grep -c '\\.cubin\$' || true" 2>/dev/null || echo 0)"
      head_cubins="${head_cubins##*$'\n'}"
      worker_cubins="${worker_cubins##*$'\n'}"
      [[ "$head_cubins" =~ ^[0-9]+$ ]] || head_cubins=0
      [[ "$worker_cubins" =~ ^[0-9]+$ ]] || worker_cubins=0
      warm_cubins=$(( head_cubins < worker_cubins ? head_cubins : worker_cubins ))
      if [ "${warm_cubins:-0}" -lt 4 ] && [ "$eff_cap_bytes" -gt "$COLD_JIT_KV_RESERVE_BYTES" ]; then
        eff_cap_bytes=$((eff_cap_bytes - COLD_JIT_KV_RESERVE_BYTES))
        reserve_gib="$(awk -v b="$COLD_JIT_KV_RESERVE_BYTES" 'BEGIN { printf "%.2f", b / 1073741824.0 }')"
        echo "INFO: cold TileLang cache (<4 cubins on HEAD/WORKER) -> reserving ${reserve_gib} GiB JIT headroom (eff_cap_bytes=${eff_cap_bytes})" >&2
      fi
    fi

    if [ "$eff_cap_bytes" -gt 0 ]; then
      head_avail_kb="$(ssh "$HEAD" "awk '/^MemAvailable:/ {print \$2}' /proc/meminfo")"
      worker_avail_kb="$(ssh "$WORKER" "awk '/^MemAvailable:/ {print \$2}' /proc/meminfo")"
      min_avail_kb=$(( head_avail_kb < worker_avail_kb ? head_avail_kb : worker_avail_kb ))
      kv_decision="$(awk \
        -v avail_kb="$min_avail_kb" \
        -v non_kv_gib="$HY41_NON_KV_RSS_GIB" \
        -v headroom_gib="$MIN_STEADY_HEADROOM_GIB" \
        -v cap_bytes="$eff_cap_bytes" \
        'BEGIN {
          avail_b = avail_kb * 1024.0;
          allow_b = avail_b - (non_kv_gib + headroom_gib) * 1073741824.0;
          floor_b = 4.0 * 1073741824.0;
          if (allow_b >= cap_bytes) { mode = "cap"; use_b = cap_bytes; }
          else { mode = "clamp"; use_b = (allow_b > floor_b) ? allow_b : floor_b; }
          use_aligned = int(use_b / 1048576.0) * 1048576;
          printf "%s %.0f %.2f %.2f %.2f", mode, use_aligned, use_aligned/1073741824.0, avail_b/1073741824.0, allow_b/1073741824.0;
        }')"
      read -r kv_mode use_kv_bytes use_kv_gib min_avail_gib allow_kv_gib <<<"$kv_decision"
      serve+=(--kv-cache-memory-bytes "$use_kv_bytes")
      echo "INFO: KV pool (${kv_mode}): --kv-cache-memory-bytes ${use_kv_bytes} (${use_kv_gib} GiB; min_avail=${min_avail_gib} GiB, allow_kv=${allow_kv_gib} GiB)" >&2
    fi

    if [ "$MEMGUARD_ENABLE" = "1" ]; then
      sync_memguard
      arm_memguard "$WORKER" startup prelaunch &
      _mg_w=$!
      arm_memguard "$HEAD" startup prelaunch &
      _mg_h=$!
      wait "$_mg_w" && wait "$_mg_h"
    fi
    head_host_ip="${HEAD_HOST_IP:-$MASTER}"
    worker_host_ip="${WORKER_HOST_IP:-${WORKER_SYNC_IP:-}}"
    if [ -z "$worker_host_ip" ]; then
      worker_host_ip="$(ssh "$WORKER" "ip -4 route get $(printf '%q' "$MASTER") 2>/dev/null | awk '{for(i=1;i<=NF;i++) if(\$i==\"src\"){print \$(i+1); exit}}'")"
    fi
    worker_env_args=("${env_args[@]}")
    [ -n "$worker_host_ip" ] && worker_env_args+=(-e "VLLM_HOST_IP=$worker_host_ip")
    head_env_args=("${env_args[@]}" -e "VLLM_HOST_IP=$head_host_ip")
    ssh "$WORKER" "docker run -d --name $NAME $(q "${run_args[@]}" "${worker_env_args[@]}" "$image" "${serve[@]}" "$@" --node-rank 1 --headless)" &
    _run_w=$!
    ssh "$HEAD" "docker run -d --name $NAME $(q "${run_args[@]}" "${head_env_args[@]}" "$image" "${serve[@]}" "$@" --node-rank 0)" &
    _run_h=$!
    wait "$_run_w" && wait "$_run_h"
    if [ "${NO_WAIT:-0}" != "1" ]; then
      wait_for_health
      for _pn in "$HEAD" "$WORKER"; do
        ssh "$_pn" "sudo -n sysctl -qw vm.swappiness=1 >/dev/null 2>&1 || true; sudo -n sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true" &
      done
      wait
      if [ "$MEMGUARD_ENABLE" = "1" ]; then
        arm_memguard "$HEAD" steady running &
        _smg_h=$!
        arm_memguard "$WORKER" steady running &
        _smg_w=$!
        wait "$_smg_h" && wait "$_smg_w"
      fi
    fi
    ;;
  down)
    for node in "$HEAD" "$WORKER"; do
      stop_memguard "$node"
      ssh "$node" "docker rm -f $NAME >/dev/null 2>&1 || true; sudo -n rm -f /dev/shm/psm_* /dev/shm/sem.mp-* 2>/dev/null || true; docker image prune -f >/dev/null 2>&1 || true" || true
    done
    ;;
  guard)
    action="${2:-steady}"
    case "$action" in
      steady)
        sync_memguard
        for node in "$HEAD" "$WORKER"; do arm_memguard "$node" steady running; done
        ;;
      stop)
        for node in "$HEAD" "$WORKER"; do stop_memguard "$node"; done
        ;;
      *) echo "usage: $0 guard [steady|stop]" >&2; exit 2 ;;
    esac
    ;;
  logs)
    node="$HEAD"; [ "${2:-head}" = worker ] && node="$WORKER"
    ssh "$node" "docker logs --tail ${TAIL:-60} $NAME 2>&1 | grep -v VLLM_API_KEY"
    ;;
  status)
    for node in "$HEAD" "$WORKER"; do
      mg="$(ssh "$node" "sudo -n systemctl is-active ${NAME}-memguard.service 2>/dev/null || true")"
      [ -n "$mg" ] || mg="inactive"
      echo "$node: $(ssh "$node" "docker ps --filter name=$NAME --format '{{.Status}}'") $(ssh "$node" "grep -E '^MemAvailable' /proc/meminfo") memguard=$mg"
    done
    echo "health $(probe_health_code || true)"
    ;;
  *)
    sed -n '2,12p' "$0"; exit 2 ;;
esac
