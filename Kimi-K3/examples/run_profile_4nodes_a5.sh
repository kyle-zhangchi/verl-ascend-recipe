#!/usr/bin/env bash
set -euo pipefail

action=${1:-check}
precision=${2:-bf16}
case "$action" in
    run|check) ;;
    *) echo "Usage: $0 {check|run} {bf16|w4a8} [run-id]" >&2; exit 2 ;;
esac
case "$precision" in
    bf16|w4a8) ;;
    *) echo "Invalid precision: $precision" >&2; exit 2 ;;
esac

if [[ "$action" == run && $# != 3 ]]; then
    echo "A run ID shared by all four nodes is required." >&2
    exit 2
fi
run_id=${3:-preview}
if [[ ! "$run_id" =~ ^[A-Za-z][A-Za-z0-9_-]{0,15}$ ]]; then
    echo "Invalid run ID: $run_id" >&2
    exit 2
fi

package=$(cd -- "$(dirname -- "$0")" && pwd -P)
root="${KIMI_RELEASE_ROOT:-$PWD}"
output_root="${KIMI_PROFILE_ROOT:-$root/verl/logs/kimi_k3_profile_runs}"
export MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR to the head training-network IP}"
export RAY_PORT="${RAY_PORT:-4578}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-data0.172}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}"
export KIMI_PRECISION="$precision"
export KIMI_IPC_BUCKET_MB=1024
export KIMI_BENCH_RESPONSE_LENGTH=2048 KIMI_BENCH_IGNORE_EOS=true
export VERL_TOTAL_TRAINING_STEPS=10 VERL_SAVE_FREQ=10 VERL_RESUME_MODE=disable
export VERL_SAVE_ROLLOUT=true VERL_RESUME_FROM_PATH=""
export VERL_RUN_NAME="kimi_k3_profile_${run_id}_$precision"
export KIMI_PROFILE_PACKAGE="$package"
export KIMI_PROFILE_OUTPUT="$output_root/$run_id/$precision"
export KIMI_PROFILE_RAY_DIR="/tmp/k3p-$run_id-$precision"
export KIMI_SHARED_TRAIN_LOG_DIR="$KIMI_PROFILE_OUTPUT"

if [[ "$action" == check ]]; then
    export KIMI_PROFILE_CHECK=1
else
    export KIMI_PROFILE_CHECK=0
    node_ip=$(ip -4 -o addr show dev "$HCCL_SOCKET_IFNAME" scope global |
        awk 'NR==1 {sub(/\/.*/, "", $4); print $4}')
    : "${node_ip:?No training-network IPv4 address on selected interface}"
    if ps -C gcs_server,raylet -o stat= | grep -Eq '^[[:space:]]*[^[:space:]Z]'; then
        echo "A Ray session is already active in this container." >&2
        exit 1
    fi
    if [[ "$node_ip" == "$MASTER_ADDR" ]]; then
        mkdir -p -- "$(dirname -- "$KIMI_PROFILE_OUTPUT")"
        mkdir -- "$KIMI_PROFILE_OUTPUT"
    fi
fi
exec bash "$package/ray_start_4nodes_a5.sh"
