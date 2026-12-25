#!/usr/bin/env bash
# Serve Tencent Hy4.1-flash (NVFP4 + FP8 Engram + BF16/FP8 DFly2.1) at TP2 on two DGX Sparks.
#   scripts/tp2.sh up [image] [extra serve args...]
#   scripts/tp2.sh down | logs [head|worker] | status | guard [steady|stop]
#
# Profiles:
#   PROFILE=lossless (default): W4A16_NVFP4 MoE (Marlin FP4xBF16, KL=0.0179), FP32 router, on-load PTPC FP8 DFly2.1
#   PROFILE=fast              : W4A4 NVFP4 MoE (289 TFLOP/s prefill), BF16->FP32 Tensor Core router, on-load PTPC FP8 DFly2.1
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
MODEL="${MODEL:-$HOME/models/Xylolabs-Hy4.1-flash-NVFP4}"
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/spark-hy41-jit}"
NAME="${CONTAINER_NAME:-hy41-tp2}"

PROFILE="${PROFILE:-lossless}"
case "$PROFILE" in
  lossless)
    _DEF_MOE_MODE="w4a16"
    _DEF_BF16_ROUTER="0"
    _DEF_DFLY_FP8="1"
    _DEF_MLA_EXTEND="0"
    _DEF_ONESHOT_NORM="0"
    _DEF_ROUTER_TOPK="0"
    _DEF_GATE_MUL="0"
    _DEF_ENGRAM="0"
    ;;
  fast)
    _DEF_MOE_MODE="w4a4"
    _DEF_BF16_ROUTER="1"
    _DEF_DFLY_FP8="1"
    _DEF_MLA_EXTEND="2"
    _DEF_ONESHOT_NORM="1"
    _DEF_ROUTER_TOPK="1"
    _DEF_GATE_MUL="1"
    _DEF_ENGRAM="1"
    ;;
  *)
    echo "Unknown PROFILE='$PROFILE' (expected lossless or fast)" >&2
    exit 2
    ;;
esac

SPARK_HY41_NVFP4_MOE_MODE="${SPARK_HY41_NVFP4_MOE_MODE:-$_DEF_MOE_MODE}"
SPARK_HY41_MOE_BACKEND="${SPARK_HY41_MOE_BACKEND:-}"
SPARK_HY41_BF16_ROUTER_GEMM="${SPARK_HY41_BF16_ROUTER_GEMM:-$_DEF_BF16_ROUTER}"
SPARK_HY41_DFLY_ONLOAD_FP8="${SPARK_HY41_DFLY_ONLOAD_FP8:-$_DEF_DFLY_FP8}"
SPARK_HY41_PF_DISCARD_L2="${SPARK_HY41_PF_DISCARD_L2:-1}"
SPARK_HY41_PROMPT_LOGPROB_CHUNK="${SPARK_HY41_PROMPT_LOGPROB_CHUNK:-128}"
SPARK_HY41_SM121_MLA_EXTEND="${SPARK_HY41_SM121_MLA_EXTEND:-$_DEF_MLA_EXTEND}"
SPARK_HY41_SM121_MLA_SWA_MIN_ROWS="${SPARK_HY41_SM121_MLA_SWA_MIN_ROWS:-16}"
SPARK_HY41_SM121_MLA_SPARSE_MIN_ROWS="${SPARK_HY41_SM121_MLA_SPARSE_MIN_ROWS:-32}"
SPARK_HY41_SM121_ONESHOT_NORM="${SPARK_HY41_SM121_ONESHOT_NORM:-$_DEF_ONESHOT_NORM}"
SPARK_HY41_SM121_ROUTER_TOPK="${SPARK_HY41_SM121_ROUTER_TOPK:-$_DEF_ROUTER_TOPK}"
SPARK_HY41_SM121_GATE_MUL="${SPARK_HY41_SM121_GATE_MUL:-$_DEF_GATE_MUL}"
SPARK_HY41_SM121_ENGRAM="${SPARK_HY41_SM121_ENGRAM:-$_DEF_ENGRAM}"

_DEFAULT_SPEC_CONFIG='{"method":"dfly","num_speculative_tokens":7}'
SPEC_CONFIG="${SPEC_CONFIG:-$_DEFAULT_SPEC_CONFIG}"
MEMGUARD_DIR="${MEMGUARD_DIR:-$HOME/.local/libexec/spark-hy41}"
MEMGUARD_ENABLE="${MEMGUARD_ENABLE:-1}"
MEMGUARD_STARTUP_GIB="${MEMGUARD_STARTUP_GIB:-4}"
MEMGUARD_STARTUP_INTERVAL="${MEMGUARD_STARTUP_INTERVAL:-0.25}"
MEMGUARD_STARTUP_WAIT="${MEMGUARD_STARTUP_WAIT:-180}"
MEMGUARD_STEADY_GIB="${MEMGUARD_STEADY_GIB:-3}"
MEMGUARD_STEADY_INTERVAL="${MEMGUARD_STEADY_INTERVAL:-2}"
MEMGUARD_WARN_GIB="${MEMGUARD_WARN_GIB:-0}"
WAIT_HEALTH_SECONDS="${WAIT_HEALTH_SECONDS:-600}"
DEFRAG_BEFORE_START="${DEFRAG_BEFORE_START:-1}"

# SparkNet v0.9.4 + CX7 RoCEv2 defaults (VLLM_DISABLE_PYNCCL=0 keeps 1-hop PyNCCL RDMA for >2 MiB TP2 prefill)
VLLM_DISABLE_PYNCCL="${VLLM_DISABLE_PYNCCL:-0}"
VLLM_ROCE_ALLREDUCE="${VLLM_ROCE_ALLREDUCE:-1}"
VLLM_ROCE_CPU_AFFINITY="${VLLM_ROCE_CPU_AFFINITY:-1}"
VLLM_SHARE_PYNCCL_COMMS="${VLLM_SHARE_PYNCCL_COMMS:-1}"
SPARKNET_ROCE_HCA="${SPARKNET_ROCE_HCA:-rocep1s0f0,roceP2p1s0f0}"
SPARKNET_ROCE_TOPOLOGY="${SPARKNET_ROCE_TOPOLOGY:-direct}"
SPARKNET_ROCE_PROXY_CPU="${SPARKNET_ROCE_PROXY_CPU:-fast}"
SPARKNET_ROCE_MESH_WORKER_CPU="${SPARKNET_ROCE_MESH_WORKER_CPU:-fast}"
SPARKNET_ROCE_DIRECT_MESH_MB="${SPARKNET_ROCE_DIRECT_MESH_MB:-896}"
SPARKNET_MULTI_CTA="${SPARKNET_MULTI_CTA:-0}"
VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS="${VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS:-trtllm_fp8_per_tensor_scale_moe,trtllm_fp8_block_scale_moe}"

# GB10 UMA KV pool cap (Xylolabs NVFP4 + FP8 Engram = ~78.0 GiB/rank; 1M context = ~8.07 GiB/rank)
KV_CACHE_MAX_BYTES="${KV_CACHE_MAX_BYTES:-20401094656}"   # 19.00 GiB (~2.47M tokens @ 1M)
HY41_NON_KV_RSS_GIB="${HY41_NON_KV_RSS_GIB:-90.0}"
MIN_STEADY_HEADROOM_GIB="${MIN_STEADY_HEADROOM_GIB:-7.2}"
COLD_JIT_KV_RESERVE_BYTES="${COLD_JIT_KV_RESERVE_BYTES:-1610612736}" # 1.50 GiB cold TileLang JIT margin
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.89}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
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
  -e PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.85
  -e VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=67108864
  -e "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=${VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS}"
  -e TILELANG_CACHE_DIR=/root/.cache/tilelang
  -e TRITON_CACHE_DIR=/root/.cache/triton
  -e CUDA_CACHE_PATH=/root/.cache/nv/ComputeCache
  -e "SPARK_HY41_NVFP4_MOE_MODE=${SPARK_HY41_NVFP4_MOE_MODE}"
  -e "SPARK_HY41_BF16_ROUTER_GEMM=${SPARK_HY41_BF16_ROUTER_GEMM}"
  -e "SPARK_HY41_DFLY_ONLOAD_FP8=${SPARK_HY41_DFLY_ONLOAD_FP8}"
  -e "SPARK_HY41_PF_DISCARD_L2=${SPARK_HY41_PF_DISCARD_L2}"
  -e "SPARK_HY41_PROMPT_LOGPROB_CHUNK=${SPARK_HY41_PROMPT_LOGPROB_CHUNK}"
  -e "SPARK_HY41_SM121_MLA_EXTEND=${SPARK_HY41_SM121_MLA_EXTEND}"
  -e "SPARK_HY41_SM121_MLA_SWA_MIN_ROWS=${SPARK_HY41_SM121_MLA_SWA_MIN_ROWS}"
  -e "SPARK_HY41_SM121_MLA_SPARSE_MIN_ROWS=${SPARK_HY41_SM121_MLA_SPARSE_MIN_ROWS}"
  -e "SPARK_HY41_SM121_ONESHOT_NORM=${SPARK_HY41_SM121_ONESHOT_NORM}"
  -e "SPARK_HY41_SM121_ROUTER_TOPK=${SPARK_HY41_SM121_ROUTER_TOPK}"
  -e "SPARK_HY41_SM121_GATE_MUL=${SPARK_HY41_SM121_GATE_MUL}"
  -e "SPARK_HY41_SM121_ENGRAM=${SPARK_HY41_SM121_ENGRAM}"
  -e "VLLM_DISABLE_PYNCCL=${VLLM_DISABLE_PYNCCL}"
  -e "VLLM_ROCE_ALLREDUCE=${VLLM_ROCE_ALLREDUCE}"
  -e "VLLM_ROCE_CPU_AFFINITY=${VLLM_ROCE_CPU_AFFINITY}"
  -e "VLLM_SHARE_PYNCCL_COMMS=${VLLM_SHARE_PYNCCL_COMMS}"
  -e "SPARKNET_ROCE_HCA=${SPARKNET_ROCE_HCA}"
  -e "SPARKNET_ROCE_TOPOLOGY=${SPARKNET_ROCE_TOPOLOGY}"
  -e "SPARKNET_ROCE_PROXY_CPU=${SPARKNET_ROCE_PROXY_CPU}"
  -e "SPARKNET_ROCE_MESH_WORKER_CPU=${SPARKNET_ROCE_MESH_WORKER_CPU}"
  -e "SPARKNET_ROCE_DIRECT_MESH_MB=${SPARKNET_ROCE_DIRECT_MESH_MB}"
  -e "SPARKNET_MULTI_CTA=${SPARKNET_MULTI_CTA}"
  -e NCCL_NET=IB -e NCCL_NET_PLUGIN=none -e NCCL_IB_DISABLE=0
  -e NCCL_IB_HCA==rocep1s0f0,roceP2p1s0f0 -e NCCL_IB_MERGE_NICS=1
  -e NCCL_IB_GID_INDEX=3 -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_IB_ADDR_FAMILY=AF_INET
  -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_CROSS_NIC=1
  -e NCCL_SOCKET_IFNAME=enp1s0f0np0 -e GLOO_SOCKET_IFNAME=enp1s0f0np0 -e TP_SOCKET_IFNAME=enp1s0f0np0
  -e NCCL_P2P_DISABLE=1 -e NCCL_SHM_DISABLE=1 -e NCCL_NVLS_ENABLE=0 -e NCCL_MNNVL_ENABLE=0
  -e NCCL_CUMEM_ENABLE=1 -e NCCL_CUMEM_HOST_ENABLE=0 -e NCCL_IGNORE_CPU_AFFINITY=1
  -e NCCL_DEBUG=WARN -e NCCL_DEBUG_SUBSYS=INIT
)
for kv in ${EXTRA_ENV:-}; do env_args+=(-e "$kv"); done

run_args=(
  --network=host --ipc=host --gpus=all --device=/dev/infiniband:/dev/infiniband:rwm
  --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 --ulimit=stack=67108864:67108864 --shm-size=16g
  --security-opt=seccomp=unconfined --cpuset-cpus=5-19
  -v "$MODEL:/models/hy41:ro" -v "$CACHE_DIR:/root/.cache"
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
for m in ${EXTRA_MOUNTS:-}; do run_args+=(-v "$m"); done

read -r -a _served_model_names <<<"$SERVED_MODEL_NAME"
if [ -n "${WEIGHTLESS_STEER_PATH:-}" ] && [ -n "${WEIGHTLESS_STEER_MODEL:-}" ]; then
  _has_steered=0
  for _m in "${_served_model_names[@]}"; do
    [ "$_m" = "$WEIGHTLESS_STEER_MODEL" ] && _has_steered=1
  done
  [ "$_has_steered" = "0" ] && _served_model_names+=("$WEIGHTLESS_STEER_MODEL")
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
  --reasoning-parser hy_v4 --tool-call-parser hy_v4 --enable-auto-tool-choice
  --engram-config '{"cpu_offload":false}'
)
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
  for node in "$HEAD" "$WORKER"; do
    tar -C "$ROOT/scripts" -cf - memguard.sh memguard-start.sh \
      | ssh "$node" "mkdir -p \"$MEMGUARD_DIR\" && tar -xf - -C \"$MEMGUARD_DIR\" && chmod 755 \"$MEMGUARD_DIR/memguard.sh\" \"$MEMGUARD_DIR/memguard-start.sh\""
  done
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
      echo "API healthy at http://${API_HOST}:${API_PORT}/health (profile=${PROFILE}, moe=${SPARK_HY41_NVFP4_MOE_MODE}${SPARK_HY41_MOE_BACKEND:+/${SPARK_HY41_MOE_BACKEND}}, bf16_router=${SPARK_HY41_BF16_ROUTER_GEMM}, mla_ext=${SPARK_HY41_SM121_MLA_EXTEND}, oneshot_norm=${SPARK_HY41_SM121_ONESHOT_NORM}, rtopk=${SPARK_HY41_SM121_ROUTER_TOPK}, dfly_fp8=${SPARK_HY41_DFLY_ONLOAD_FP8})"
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
    sleep 2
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
    for node in "$HEAD" "$WORKER"; do
      ssh "$node" "docker image inspect $image >/dev/null && test -f $MODEL/config.json" \
        || { echo "$node: missing $image or $MODEL" >&2; exit 1; }
      if [ -n "${WEIGHTLESS_STEER_PATH:-}" ]; then
        ssh "$node" "test -f $(printf '%q' "$WEIGHTLESS_STEER_PATH")" || { echo "$node: missing WEIGHTLESS_STEER_PATH=$WEIGHTLESS_STEER_PATH" >&2; exit 1; }
      fi
    done
    for node in "$WORKER" "$HEAD"; do
      stop_memguard "$node"
      ssh "$node" "docker rm -f $NAME >/dev/null 2>&1 || true; rm -f /dev/shm/psm_* 2>/dev/null || true"
      if [ "$DEFRAG_BEFORE_START" = "1" ]; then
        ssh "$node" "sudo -n sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null && echo 1 | sudo -n tee /proc/sys/vm/compact_memory >/dev/null"
      fi
    done

    eff_cap_bytes="$KV_CACHE_MAX_BYTES"
    if [ "$eff_cap_bytes" -gt 0 ] && [ "$COLD_JIT_KV_RESERVE_BYTES" -gt 0 ]; then
      warm_cubins="$(ssh "$HEAD" "find \"$CACHE_DIR/tilelang\" -name '*.cubin' 2>/dev/null | head -n 4 | wc -l" || echo 0)"
      if [ "${warm_cubins:-0}" -lt 4 ] && [ "$eff_cap_bytes" -gt "$COLD_JIT_KV_RESERVE_BYTES" ]; then
        eff_cap_bytes=$((eff_cap_bytes - COLD_JIT_KV_RESERVE_BYTES))
        echo "INFO: cold TileLang cache (<4 cubins) -> reserving 1.50 GiB JIT headroom (eff_cap_bytes=${eff_cap_bytes})" >&2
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
      arm_memguard "$WORKER" startup prelaunch
      arm_memguard "$HEAD" startup prelaunch
    fi
    head_host_ip="${HEAD_HOST_IP:-$MASTER}"
    worker_host_ip="${WORKER_HOST_IP:-${WORKER_SYNC_IP:-}}"
    if [ -z "$worker_host_ip" ]; then
      worker_host_ip="$(ssh "$WORKER" "ip -4 route get $(printf '%q' "$MASTER") 2>/dev/null | awk '{for(i=1;i<=NF;i++) if(\$i==\"src\"){print \$(i+1); exit}}'")"
    fi
    worker_env_args=("${env_args[@]}")
    [ -n "$worker_host_ip" ] && worker_env_args+=(-e "VLLM_HOST_IP=$worker_host_ip")
    head_env_args=("${env_args[@]}" -e "VLLM_HOST_IP=$head_host_ip")
    ssh "$WORKER" "docker run -d --name $NAME $(q "${run_args[@]}" "${worker_env_args[@]}" "$image" "${serve[@]}" "$@" --node-rank 1 --headless)"
    ssh "$HEAD" "docker run -d --name $NAME $(q "${run_args[@]}" "${head_env_args[@]}" "$image" "${serve[@]}" "$@" --node-rank 0)"
    if [ "${NO_WAIT:-0}" != "1" ]; then
      wait_for_health
      if [ "$MEMGUARD_ENABLE" = "1" ]; then
        arm_memguard "$HEAD" steady running
        arm_memguard "$WORKER" steady running
      fi
    fi
    ;;
  down)
    for node in "$HEAD" "$WORKER"; do
      stop_memguard "$node"
      ssh "$node" "docker rm -f $NAME; rm -f /dev/shm/psm_* 2>/dev/null || true" || true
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
    sed -n '2,9p' "$0"; exit 2 ;;
esac
