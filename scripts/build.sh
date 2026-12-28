#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
# Build the standalone spark-hy41 Docker image locally or on a remote Spark node.
#   scripts/build.sh [local|<ssh-node>] [--sync-to <ssh-peer>] [--allow-live]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

NODE="local"
SYNC_TO=""
ALLOW_LIVE=0
if [ $# -ge 1 ] && [[ "$1" != --* ]]; then
  NODE="$1"
  shift
elif [ -n "${HEAD:-}" ]; then
  NODE="$HEAD"
fi
while [ $# -gt 0 ]; do
  case "$1" in
    --sync-to) SYNC_TO="${2:?missing peer}"; shift 2 ;;
    --allow-live) ALLOW_LIVE=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

NAME="${CONTAINER_NAME:-hy41-tp2}"
check_not_serving() {
  local target="$1" running=""
  [ "$ALLOW_LIVE" = "1" ] && return 0
  if [ "$target" = "local" ]; then
    running="$(docker ps --format '{{.Names}}' 2>/dev/null | grep -E "^(${NAME}|ernie-tp2|hy41-dfly21-cpt|m5nano-tp2)$" || true)"
  else
    running="$(ssh "$target" "docker ps --format '{{.Names}}' 2>/dev/null | grep -E '^(${NAME}|ernie-tp2|hy41-dfly21-cpt|m5nano-tp2)\$' || true")"
  fi
  if [ -n "$running" ]; then
    echo "ERROR: GPU container '$running' is running on $target (~115 GiB UMA resident)." >&2
    echo "       Stop it first to avoid tripping memguard during build/load, or pass --allow-live." >&2
    exit 1
  fi
}

reclaim_docker_uma() {
  local target="$1"
  local cmd='if [ -z "$(docker ps -q 2>/dev/null)" ]; then sudo -n systemctl restart docker 2>/dev/null || true; fi; sudo -n sync 2>/dev/null && echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true'
  if [ "$target" = "local" ]; then
    [ "$ALLOW_LIVE" = "1" ] || eval "$cmd"
  else
    [ "$ALLOW_LIVE" = "1" ] || ssh "$target" "$cmd"
  fi
}

check_not_serving "$NODE"
[ -n "$SYNC_TO" ] && check_not_serving "$SYNC_TO"

REV="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo wave0)"
IMAGE="${IMAGE_NAME:-spark-hy41}:${REV}"

echo "Building standalone image $IMAGE on $NODE..."

if [ "$NODE" = "local" ]; then
  DOCKER_BUILDKIT=1 docker build \
    -t "$IMAGE" \
    --build-arg "VLLM_REV=$REV" \
    "$ROOT"
else
  ssh "$NODE" "mkdir -p ~/.cache/spark-hy41-buildctx"
  rsync -az --checksum --delete \
    "$ROOT/Dockerfile" \
    "$ROOT/requirements" \
    "$ROOT/patches" \
    "$ROOT/csrc" \
    "$ROOT/overlay" \
    "${NODE}:.cache/spark-hy41-buildctx/"
  ssh "$NODE" "DOCKER_BUILDKIT=1 docker build -t $(printf '%q' "$IMAGE") --build-arg VLLM_REV=$(printf '%q' "$REV") ~/.cache/spark-hy41-buildctx"
fi

echo "Built $IMAGE on $NODE"
[ -n "$SYNC_TO" ] || reclaim_docker_uma "$NODE"

if [ -n "$SYNC_TO" ]; then
  SYNC_PORT="${SYNC_PORT:-29599}"
  if [ -n "${WORKER_SYNC_IP:-}" ]; then
    echo "Streaming $IMAGE from $NODE to $SYNC_TO directly over ${WORKER_SYNC_IP}:${SYNC_PORT} (zstd)..."
    ssh "$SYNC_TO" "set -euo pipefail; python3 -c 'import socket,sys; s=socket.create_server((\"${WORKER_SYNC_IP}\",${SYNC_PORT}),reuse_port=True); s.settimeout(120.0); c,_=s.accept(); s.close(); out=sys.stdout.buffer; [out.write(d) for d in iter(lambda:c.recv(4<<20),b\"\")]; out.flush()' | zstd -d | docker load" &
    RECV_PID=$!
    _send_py="import socket,sys,time
c=None
for i in range(60):
    try:
        c=socket.create_connection((\"${WORKER_SYNC_IP}\",${SYNC_PORT}),timeout=5.0)
        break
    except OSError:
        if i==59: raise
        time.sleep(0.5)
inp=sys.stdin.buffer
for d in iter(lambda:inp.read(4<<20),b\"\"):
    c.sendall(d)
c.close()"
    _send_b64="$(printf '%s' "$_send_py" | base64 | tr -d '\n')"
    send_rc=0
    if [ "$NODE" = "local" ]; then
      ( set -euo pipefail; docker save "$IMAGE" | zstd -T0 -1 | python3 -c "$_send_py" ) || send_rc=$?
    else
      ssh "$NODE" "set -euo pipefail; docker save '${IMAGE}' | zstd -T0 -1 | python3 -c 'import base64; exec(base64.b64decode(\"${_send_b64}\").decode())'" || send_rc=$?
    fi
    if [ "$send_rc" -ne 0 ]; then
      kill "$RECV_PID" 2>/dev/null || true
      wait "$RECV_PID" 2>/dev/null || true
      exit "$send_rc"
    fi
    wait "$RECV_PID"
  else
    echo "Streaming $IMAGE from $NODE to $SYNC_TO via SSH (zstd)..."
    if [ "$NODE" = "local" ]; then
      docker save "$IMAGE" | zstd -T0 -1 | ssh "$SYNC_TO" "set -euo pipefail; zstd -d | docker load"
    else
      ssh "$NODE" "set -euo pipefail; docker save '${IMAGE}' | zstd -T0 -1" | ssh "$SYNC_TO" "set -euo pipefail; zstd -d | docker load"
    fi
  fi
  reclaim_docker_uma "$NODE"
  reclaim_docker_uma "$SYNC_TO"
  echo "Synced $IMAGE to $SYNC_TO"
fi
