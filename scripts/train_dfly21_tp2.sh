#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
# End-to-end 2x DGX Spark (GB10 SM121, 200GbE CX7 RoCE) TP=2 launcher for DFly2.1 Sidecar CPT:
#   1. ./scripts/train_dfly21_tp2.sh rollout   # collect T=0.9, top_p=1.0 High-think + ko/en prose + code rollouts from live tp2.sh
#   2. ./scripts/train_dfly21_tp2.sh train     # stop serving container, run TP=2 HeadwiseMuonAdamW + lk_hybrid(eta=3.0) + reach_worth + e2e_tv=0.5 CPT, sync sidecar
#   3. ./scripts/train_dfly21_tp2.sh sync      # distribute consolidated dfly21_override.safetensors to HEAD & WORKER
#   4. ./scripts/train_dfly21_tp2.sh serve     # relaunch tp2.sh with DFLY_OVERRIDE_PATH mounted read-only (153.6 GiB target checkpoint untouched)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

REV="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo wave13)"
IMAGE="${IMAGE:-${IMAGE_NAME:-spark-hy41}:${REV}}"

HEAD="${HEAD:-spark-f124}"
WORKER="${WORKER:-spark-ab5b}"
MASTER="${MASTER:-192.168.200.5}"
WORKER_SYNC_IP="${WORKER_SYNC_IP:-192.168.200.6}"
TRAIN_PORT="${TRAIN_PORT:-29541}"
API_HOST="${API_HOST:-192.168.0.107}"
API_PORT="${API_PORT:-8100}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Hy4.1-flash}"

MODEL="${MODEL:-$HOME/models/Xylolabs-Hy4.1-flash-NVFP4}"
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/spark-hy41-jit}"
RUN_DIR="${DFLY21_RUN_DIR:-$HOME/runs/dfly21-cpt}"
PROMPTS_JSONL="${DFLY21_PROMPTS_JSONL:-$RUN_DIR/prompts_8k_35_25_20_20.jsonl}"
if [ -z "${DFLY21_ROLLOUT_JSONL:-}" ] && [ -s "$RUN_DIR/train_combined_2400.jsonl" ]; then
  ROLLOUT_JSONL="$RUN_DIR/train_combined_2400.jsonl"
else
  ROLLOUT_JSONL="${DFLY21_ROLLOUT_JSONL:-$RUN_DIR/rollouts_t09_highthink.jsonl}"
fi
VAL_ROLLOUT_JSONL="${DFLY21_VAL_ROLLOUT_JSONL:-$RUN_DIR/val80_rollouts.jsonl}"
RESUME_OVERRIDE="${DFLY21_RESUME_OVERRIDE:-}"
SIDECAR_OUT="${DFLY_OVERRIDE_PATH:-$RUN_DIR/dfly21_override.safetensors}"
TRAIN_CONTAINER="${TRAIN_CONTAINER_NAME:-hy41-dfly21-cpt}"
SERVE_CONTAINER="${CONTAINER_NAME:-hy41-tp2}"

# Serving-aligned CoT-focused CPT hyperparameters (`serving-greedy` Top-1024 Forward KL + length-scaled CoT anchors)
STAGE="${DFLY21_STAGE:-2}"                       # 1 = fast heads (mtp_fusion+logit_correction+confidence_head), 2 = full 5L+heads 0.85B CPT
OBJECTIVE="${DFLY21_OBJECTIVE:-serving-greedy}"  # serving-greedy = marginal-exact Top-K Forward KL (T_kl=1.0, rev_kl=0.0) + P_0.9(argmax) D-PACE & conf calibration
OPTIMIZER="${DFLY21_OPTIMIZER:-adamw}"           # scale-aware FP32-master AdamW (trunk 3e-6, heads 2.5x=7.5e-6, conf 10x=3e-5, gate1/2 0.05x)
LR="${DFLY21_LR:-3.0e-6}"
MIN_LR="${DFLY21_MIN_LR:-5.0e-7}"
WARMUP_RATIO="${DFLY21_WARMUP_RATIO:-0.08}"
EPOCHS="${DFLY21_EPOCHS:-1}"
MAX_STEPS="${DFLY21_MAX_STEPS:-0}"               # 0 = full 1.0 epoch over ROLLOUT_JSONL (605 steps on 2,420 unique rollouts)
GRAD_ACCUM="${DFLY21_GRAD_ACCUM:-4}"
MAX_SEQ_LEN="${DFLY21_MAX_SEQ_LEN:-4608}"
NUM_ANCHORS="${DFLY21_NUM_ANCHORS:-64}"          # max 64 anchors on long high-think CoT, scaled proportionally by response length
MIN_ANCHORS="${DFLY21_MIN_ANCHORS:-16}"
ANCHOR_REF_TOKENS="${DFLY21_ANCHOR_REF_TOKENS:-3584}"
SCALE_ANCHORS_BY_LEN="${DFLY21_SCALE_ANCHORS_BY_LEN:-1}"
NO_STRATIFY_THINK_ANSWER="${DFLY21_NO_STRATIFY_THINK_ANSWER:-1}" # natural token-proportional CoT anchors (holdout val80 ruler stays fixed!)
ANCHOR_CHUNK="${DFLY21_ANCHOR_CHUNK:-12}"
TEMPERATURE="${DFLY21_TEMPERATURE:-0.9}"
KL_TEMPERATURE="${DFLY21_KL_TEMPERATURE:-1.0}"
REVERSE_KL_WEIGHT="${DFLY21_REVERSE_KL_WEIGHT:-0.0}"
TOPK="${DFLY21_TOPK:-1024}"
LK_ETA="${DFLY21_LK_ETA:-3.0}"
DPACE_ALPHA="${DFLY21_DPACE_ALPHA:-0.80}"        # concentrate D-PACE survival weight on CoT-critical Slots 0..2
E2E_TV_WEIGHT="${DFLY21_E2E_TV_WEIGHT:-0.5}"
CONF_WEIGHT="${DFLY21_CONF_WEIGHT:-0.15}"
FREEZE_CONFIDENCE_HEAD="${DFLY21_FREEZE_CONFIDENCE_HEAD:-1}" # 1 = keep Stock T=0 confidence_head for PROFILE=fast AdaptiveVerification
VAL_ANCHORS="${DFLY21_VAL_ANCHORS:-24}"
EVAL_EVERY="${DFLY21_EVAL_EVERY:-50}"
NUM_PROMPTS="${DFLY21_NUM_PROMPTS:-8000}"
MAX_TOKENS="${DFLY21_MAX_TOKENS:-4096}"
HIGH_THINK_RATIO="${DFLY21_HIGH_THINK_RATIO:-0.61}"
USE_HF_PROMPTS="${DFLY21_USE_HF_PROMPTS:-1}"
ROLLOUT_CONCURRENCY="${DFLY21_ROLLOUT_CONCURRENCY:-8}"
TRAIN_KV_BYTES="${DFLY21_TRAIN_KV_BYTES:-4294967296}" # 4 GiB/rank frozen-target prefill KV pool -> ~40 GiB/rank free UMA for autograd
ENABLE_ACI="${DFLY21_ENABLE_ACI:-0}"
ACI_PCA_PATH="${DFLY21_ACI_PCA_PATH:-$RUN_DIR/dfly21_transfer_space_r512.safetensors}"
ACI_SIDECAR_OUT="${DFLY21_ACI_SIDECAR_OUT:-}"
ACI_R="${DFLY21_ACI_R:-512}"
ACI_A="${DFLY21_ACI_A:-256}"
ACI_STAGE1_EPOCHS="${DFLY21_ACI_STAGE1_EPOCHS:-2}"
ACI_STAGE2_EPOCHS="${DFLY21_ACI_STAGE2_EPOCHS:-1}"
ACI_STAGE3_EPOCHS="${DFLY21_ACI_STAGE3_EPOCHS:-1}"
ACI_STAGE1_LR="${DFLY21_ACI_STAGE1_LR:-6.0e-4}"
ACI_STAGE2_ACI_LR="${DFLY21_ACI_STAGE2_ACI_LR:-1.0e-4}"
ACI_STAGE3_LR="${DFLY21_ACI_STAGE3_LR:-3.0e-4}"
ACI_EMB_WEIGHT="${DFLY21_ACI_EMB_WEIGHT:-0.25}"
ACI_PSUB_INIT="${DFLY21_ACI_PSUB_INIT:-0.50}"
MAX_TRAIN_TOKENS="${DFLY21_MAX_TRAIN_TOKENS:-0}"

sync_file_to_nodes() {
  local src="$1" dst="$2"
  for node in "$HEAD" "$WORKER"; do
    ssh "$node" "mkdir -p $(printf '%q' "$(dirname "$dst")")"
    rsync -az --checksum "$src" "${node}:${dst}"
  done
}

stop_containers() {
  for node in "$WORKER" "$HEAD"; do
    ssh "$node" "
      sudo -n systemctl stop ${SERVE_CONTAINER}-memguard.service >/dev/null 2>&1 || true
      docker rm -f ${SERVE_CONTAINER} ${TRAIN_CONTAINER} >/dev/null 2>&1 || true
      sudo -n sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true
    " &
  done
  wait
}

cmd="${1:-help}"
shift || true

case "$cmd" in
  pca)
    mkdir -p "$RUN_DIR"
    python3 "$ROOT/tools/train_dfly21_cpt.py" \
      --build-aci-pca \
      --model "$MODEL" \
      --aci-r "$ACI_R" \
      --aci-pca-path "$ACI_PCA_PATH" \
      "$@"
    sync_file_to_nodes "$ACI_PCA_PATH" "$ACI_PCA_PATH"
    ;;

  prompts)
    mkdir -p "$RUN_DIR"
    python3 "$ROOT/tools/build_dfly21_prompts_8k.py" \
      --total "$NUM_PROMPTS" \
      --cache-dir "$CACHE_DIR/hf_prompt_shards" \
      --output "$PROMPTS_JSONL" \
      "$@"
    ;;

  rollout)
    mkdir -p "$RUN_DIR"
    _remote_mode=0
    _has_custom_input=0
    for _arg in "$@"; do
      case "$_arg" in
        --openrouter|--via-litellm|--via-litellm=*) _remote_mode=1 ;;
        --input-jsonl|--input-jsonl=*|--from-own-corpus|--from-own-corpus=*) _has_custom_input=1 ;;
      esac
    done
    _input_args=()
    if [ "$_has_custom_input" = "0" ] && [ "$USE_HF_PROMPTS" = "1" ]; then
      if [ ! -s "$PROMPTS_JSONL" ] || [ "$(wc -l < "$PROMPTS_JSONL")" -lt "$NUM_PROMPTS" ]; then
        echo "[prompts] Building deduplicated ${NUM_PROMPTS}-prompt 35:25:20:20 HF manifest -> $PROMPTS_JSONL..."
        python3 "$ROOT/tools/build_dfly21_prompts_8k.py" \
          --total "$NUM_PROMPTS" \
          --cache-dir "$CACHE_DIR/hf_prompt_shards" \
          --output "$PROMPTS_JSONL"
      fi
      _input_args=(--input-jsonl "$PROMPTS_JSONL")
    fi
    _tok_args=()
    if [ -f "$MODEL/tokenizer_config.json" ]; then
      _tok_args=(--tokenizer "$MODEL")
    fi
    if [ "$_remote_mode" = "1" ]; then
      _or_conc="${DFLY21_OR_CONCURRENCY:-32}"
      python3 "$ROOT/tools/rollout_dfly21_corpus.py" \
        "${_tok_args[@]}" \
        "${_input_args[@]}" \
        --num-prompts "$NUM_PROMPTS" \
        --high-think-ratio "$HIGH_THINK_RATIO" \
        --temperature "$TEMPERATURE" \
        --top-p 1.0 \
        --max-tokens "$MAX_TOKENS" \
        --concurrency "$_or_conc" \
        --output "$ROLLOUT_JSONL" \
        "$@"
    else
      python3 "$ROOT/tools/rollout_dfly21_corpus.py" \
        "${_tok_args[@]}" \
        "${_input_args[@]}" \
        --base-url "http://${API_HOST}:${API_PORT}" \
        --model "$SERVED_MODEL_NAME" \
        --num-prompts "$NUM_PROMPTS" \
        --high-think-ratio "$HIGH_THINK_RATIO" \
        --temperature "$TEMPERATURE" \
        --top-p 1.0 \
        --max-tokens "$MAX_TOKENS" \
        --concurrency "$ROLLOUT_CONCURRENCY" \
        --output "$ROLLOUT_JSONL" \
        "$@"
    fi
    ;;

  train)
    if [ ! -s "$ROLLOUT_JSONL" ]; then
      echo "ERROR: rollout corpus not found or empty: $ROLLOUT_JSONL" >&2
      echo "       Run './scripts/train_dfly21_tp2.sh rollout' against a live tp2.sh server first." >&2
      exit 1
    fi
    echo "[1/4] Staging rollout corpus and trainer onto $HEAD and $WORKER..."
    sync_file_to_nodes "$ROLLOUT_JSONL" "$ROLLOUT_JSONL"
    _val_args=()
    if [ -s "$VAL_ROLLOUT_JSONL" ]; then
      sync_file_to_nodes "$VAL_ROLLOUT_JSONL" "$VAL_ROLLOUT_JSONL"
      _val_args=(--val-rollouts "/workspace/dfly21/$(basename "$VAL_ROLLOUT_JSONL")" --val-anchors "$VAL_ANCHORS" --eval-every "$EVAL_EVERY")
    fi
    _resume_args=()
    if [ -n "$RESUME_OVERRIDE" ]; then
      if [ ! -s "$RESUME_OVERRIDE" ]; then
        echo "ERROR: DFLY21_RESUME_OVERRIDE file not found: $RESUME_OVERRIDE" >&2
        exit 1
      fi
      _resume_dst="$RUN_DIR/$(basename "$RESUME_OVERRIDE")"
      sync_file_to_nodes "$RESUME_OVERRIDE" "$_resume_dst"
      _resume_args=(--resume-override "/workspace/dfly21/$(basename "$RESUME_OVERRIDE")")
    fi
    _aci_args=()
    if [ "$ENABLE_ACI" = "1" ]; then
      if [ -s "$ACI_PCA_PATH" ]; then
        sync_file_to_nodes "$ACI_PCA_PATH" "$RUN_DIR/$(basename "$ACI_PCA_PATH")"
      fi
      _aci_args+=(
        --enable-aci
        --aci-r "$ACI_R"
        --aci-a "$ACI_A"
        --aci-pca-path "/workspace/dfly21/$(basename "$ACI_PCA_PATH")"
        --aci-stage1-epochs "$ACI_STAGE1_EPOCHS"
        --aci-stage2-epochs "$ACI_STAGE2_EPOCHS"
        --aci-stage3-epochs "$ACI_STAGE3_EPOCHS"
        --aci-stage1-lr "$ACI_STAGE1_LR"
        --aci-stage2-aci-lr "$ACI_STAGE2_ACI_LR"
        --aci-stage3-lr "$ACI_STAGE3_LR"
        --aci-emb-loss-weight "$ACI_EMB_WEIGHT"
        --aci-p-sub-init "$ACI_PSUB_INIT"
      )
      if [ -n "$ACI_SIDECAR_OUT" ]; then
        _aci_args+=(--aci-sidecar-out "/workspace/dfly21/$(basename "$ACI_SIDECAR_OUT")")
      fi
    fi
    if [ "$MAX_TRAIN_TOKENS" -gt 0 ] 2>/dev/null; then
      _aci_args+=(--max-train-tokens "$MAX_TRAIN_TOKENS")
    fi
    for node in "$HEAD" "$WORKER"; do
      ssh "$node" "mkdir -p $(printf '%q' "$RUN_DIR/work")"
      rsync -az --checksum "$ROOT/tools/train_dfly21_cpt.py" "${node}:${RUN_DIR}/work/train_dfly21_cpt.py"
    done

    echo "[2/4] Stopping serving container (${SERVE_CONTAINER}) on $HEAD & $WORKER to free UMA..."
    stop_containers

    common_docker=(
      --rm --entrypoint "" --network=host --ipc=host --gpus=all
      --device=/dev/infiniband:/dev/infiniband:rwm
      --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 --shm-size=16g
      --security-opt=seccomp=unconfined
      -v "$MODEL:/models/hy41:ro"
      -v "$CACHE_DIR:/root/.cache"
      -v "$CACHE_DIR/humming:/root/.humming"
      -v "$CACHE_DIR/dj:/root/.dj"
      -v "$CACHE_DIR/tilelang_home:/root/.tilelang"
      -v "$RUN_DIR:/workspace/dfly21"
      -e NCCL_NET=IB
      -e NCCL_NET_PLUGIN=none
      -e NCCL_IB_DISABLE=0
      -e NCCL_IB_HCA==rocep1s0f0,roceP2p1s0f0
      -e NCCL_IB_MERGE_NICS=1
      -e NCCL_IB_GID_INDEX=3
      -e NCCL_IB_ROCE_VERSION_NUM=2
      -e NCCL_IB_ADDR_FAMILY=AF_INET
      -e NCCL_IB_SUBNET_AWARE_ROUTING=1
      -e NCCL_IB_SUBNET_PREFIX_LEN=24
      -e NCCL_CROSS_NIC=1
      -e NCCL_SOCKET_IFNAME=enp1s0f0np0
      -e GLOO_SOCKET_IFNAME=enp1s0f0np0
      -e TP_SOCKET_IFNAME=enp1s0f0np0
      -e NCCL_NET_GDR_LEVEL=SYS
      -e NCCL_P2P_DISABLE=1
      -e NCCL_SHM_DISABLE=1
      -e NCCL_NVLS_ENABLE=0
      -e NCCL_MNNVL_ENABLE=0
      -e NCCL_CUMEM_ENABLE=0
      -e NCCL_CUMEM_HOST_ENABLE=0
      -e NCCL_IGNORE_CPU_AFFINITY=1
      -e "SPARK_HY41_CPT_TARGET_FP8=${SPARK_HY41_CPT_TARGET_FP8:-1}"
      -e SPARK_HY41_ENGRAM_ONLOAD_FP8=1
      -e SPARK_HY41_NVFP4_MOE_MODE=w4a16
      -e SPARK_HY41_MOE_BACKEND=humming
      -e SPARK_HY41_PREFILL_SP=0
      -e SPARK_HY41_SWA_SP_FULL_HEADS=0
      -e SPARK_HY41_SPARSE_SP_FULL_HEADS=0
      -e SPARK_HY41_MOE_SP_LOCAL_LATENT=0
      -e SPARK_HY41_DFLY_ONLOAD_FP8=0
      -e SPARK_HY41_SM121_SPARSE_MHA_PREFILL=0
    )

    train_cli=(
      torchrun
      --nnodes=2 --nproc_per_node=1
      --master_addr="$MASTER" --master_port="$TRAIN_PORT"
    )
    _conf_args=(--freeze-confidence-head)
    if [ "$FREEZE_CONFIDENCE_HEAD" = "0" ]; then
      _conf_args=(--train-confidence-head)
    fi
    _anchor_args=(--min-anchors "$MIN_ANCHORS" --anchor-ref-tokens "$ANCHOR_REF_TOKENS")
    if [ "$SCALE_ANCHORS_BY_LEN" = "0" ]; then
      _anchor_args+=(--no-scale-anchors-by-len)
    else
      _anchor_args+=(--scale-anchors-by-len)
    fi
    if [ "$NO_STRATIFY_THINK_ANSWER" = "0" ]; then
      _anchor_args+=(--stratify-think-answer)
    else
      _anchor_args+=(--no-stratify-think-answer)
    fi
    script_cli=(
      /workspace/dfly21/work/train_dfly21_cpt.py
      --mode online-vllm
      --model /models/hy41
      --rollouts "/workspace/dfly21/$(basename "$ROLLOUT_JSONL")"
      "${_val_args[@]}"
      "${_resume_args[@]}"
      "${_conf_args[@]}"
      "${_anchor_args[@]}"
      "${_aci_args[@]}"
      --output "/workspace/dfly21/$(basename "$SIDECAR_OUT")"
      --stage "$STAGE"
      --objective "$OBJECTIVE"
      --optimizer "$OPTIMIZER"
      --lr "$LR"
      --min-lr "$MIN_LR"
      --warmup-ratio "$WARMUP_RATIO"
      --epochs "$EPOCHS"
      --max-steps "$MAX_STEPS"
      --grad-accum "$GRAD_ACCUM"
      --max-seq-len "$MAX_SEQ_LEN"
      --num-anchors "$NUM_ANCHORS"
      --anchor-chunk "$ANCHOR_CHUNK"
      --temperature "$TEMPERATURE"
      --kl-temperature "$KL_TEMPERATURE"
      --reverse-kl-weight "$REVERSE_KL_WEIGHT"
      --topk "$TOPK"
      --lk-eta "$LK_ETA"
      --dpace-alpha "$DPACE_ALPHA"
      --e2e-tv-weight "$E2E_TV_WEIGHT"
      --conf-loss-weight "$CONF_WEIGHT"
      --kv-cache-memory-bytes "$TRAIN_KV_BYTES"
      "$@"
    )

    echo "[3/4] Launching 2x DGX Spark TP=2 DFly2.1 CPT (Obj=${OBJECTIVE}, Stage=${STAGE}, Opt=${OPTIMIZER}, LR=${LR}, T=${TEMPERATURE}, T_kl=${KL_TEMPERATURE}, rev_kl=${REVERSE_KL_WEIGHT}, topk=${TOPK}, dpace=${DPACE_ALPHA})..."
    _cleanup_train_containers() {
      for _n in "$WORKER" "$HEAD"; do
        ssh "$_n" "docker rm -f ${TRAIN_CONTAINER} >/dev/null 2>&1 || true" &
      done
      wait || true
    }
    trap _cleanup_train_containers INT TERM EXIT
    ssh "$WORKER" "docker run --name ${TRAIN_CONTAINER} -e VLLM_HOST_IP=${WORKER_SYNC_IP} $(printf '%q ' "${common_docker[@]}") $(printf '%q' "$IMAGE") $(printf '%q ' "${train_cli[@]}") --node_rank=1 $(printf '%q ' "${script_cli[@]}")" &
    worker_pid=$!
    ssh "$HEAD" "docker run --name ${TRAIN_CONTAINER} -e VLLM_HOST_IP=${MASTER} $(printf '%q ' "${common_docker[@]}") $(printf '%q' "$IMAGE") $(printf '%q ' "${train_cli[@]}") --node_rank=0 $(printf '%q ' "${script_cli[@]}")" &
    head_pid=$!
    first_rc=0
    wait -n "$worker_pid" "$head_pid" || first_rc=$?
    if [ "$first_rc" -ne 0 ]; then
      _cleanup_train_containers
      kill "$worker_pid" "$head_pid" 2>/dev/null || true
      wait "$worker_pid" "$head_pid" 2>/dev/null || true
      exit "$first_rc"
    fi
    second_rc=0
    wait "$worker_pid" || second_rc=$?
    wait "$head_pid" || second_rc=$?
    if [ "$second_rc" -ne 0 ]; then
      _cleanup_train_containers
      exit "$second_rc"
    fi
    trap - INT TERM EXIT

    echo "[4/4] Syncing consolidated sidecar (${SIDECAR_OUT}) from $HEAD to local & $WORKER..."
    ssh "$HEAD" "sudo -n chown \$(id -u):\$(id -g) $(printf '%q' "$SIDECAR_OUT") && chmod 644 $(printf '%q' "$SIDECAR_OUT")" || true
    mkdir -p "$(dirname "$SIDECAR_OUT")"
    rsync -az --checksum "${HEAD}:${SIDECAR_OUT}" "$SIDECAR_OUT"
    rsync -az --checksum "$SIDECAR_OUT" "${WORKER}:${SIDECAR_OUT}"
    if [ -n "$ACI_SIDECAR_OUT" ]; then
      _aci_remote="$RUN_DIR/$(basename "$ACI_SIDECAR_OUT")"
      ssh "$HEAD" "sudo -n chown \$(id -u):\$(id -g) $(printf '%q' "$_aci_remote") && chmod 644 $(printf '%q' "$_aci_remote")" || true
      mkdir -p "$(dirname "$ACI_SIDECAR_OUT")"
      rsync -az --checksum "${HEAD}:${_aci_remote}" "$ACI_SIDECAR_OUT"
      rsync -az --checksum "$ACI_SIDECAR_OUT" "${WORKER}:${ACI_SIDECAR_OUT}"
    fi
    echo "[ok] Fine-tuned DFly2.1 sidecar ready on both nodes: $SIDECAR_OUT"
    echo "     Serve with: DFLY_OVERRIDE_PATH=$SIDECAR_OUT ./scripts/tp2.sh up $IMAGE"
    ;;

  sync)
    src="${1:-$SIDECAR_OUT}"
    if [ ! -f "$src" ]; then
      echo "ERROR: sidecar file not found: $src" >&2
      exit 1
    fi
    sync_file_to_nodes "$src" "$SIDECAR_OUT"
    echo "[ok] Synced $src -> ${HEAD}:${SIDECAR_OUT} and ${WORKER}:${SIDECAR_OUT}"
    ;;

  serve)
    if ! ssh "$HEAD" "test -f $(printf '%q' "$SIDECAR_OUT")" || ! ssh "$WORKER" "test -f $(printf '%q' "$SIDECAR_OUT")"; then
      if [ -f "$SIDECAR_OUT" ]; then
        sync_file_to_nodes "$SIDECAR_OUT" "$SIDECAR_OUT"
      else
        echo "ERROR: $SIDECAR_OUT missing on $HEAD or $WORKER; run 'train' or 'sync' first." >&2
        exit 1
      fi
    fi
    if [ -n "$ACI_SIDECAR_OUT" ]; then
      if [ -f "$ACI_SIDECAR_OUT" ]; then
        sync_file_to_nodes "$ACI_SIDECAR_OUT" "$ACI_SIDECAR_OUT"
      fi
    fi
    DFLY_OVERRIDE_PATH="$SIDECAR_OUT" DFLY_ACI_SIDECAR_PATH="${ACI_SIDECAR_OUT}" SPARK_HY41_DFLY_ACI="${SPARK_HY41_DFLY_ACI:-auto}" "$ROOT/scripts/tp2.sh" up "${1:-$IMAGE}"
    ;;

  *)
    cat <<USAGE
Usage: $0 <pca|prompts|rollout|train|sync|serve> [extra args...]

Commands:
  pca       Build FP64 whitened transfer space (dfly21_transfer_space_r512.safetensors) from target lm_head
  prompts   Build deduplicated 8,000-prompt 35:25:20:20 JSONL from public HuggingFace datasets
  rollout   Collect T=0.9, top_p=1.0 High-think + ko/en prose + code rollouts from live tp2.sh
  train     Run 2x DGX Spark TP=2 DFly2.1 CPT (HeadwiseMuonAdamW + lk_hybrid + reach_worth + e2e_tv=0.5)
  sync      Copy consolidated dfly21_override.safetensors to both $HEAD and $WORKER
  serve     Launch tp2.sh with DFLY_OVERRIDE_PATH=$SIDECAR_OUT mounted read-only
USAGE
    exit 2
    ;;
esac
