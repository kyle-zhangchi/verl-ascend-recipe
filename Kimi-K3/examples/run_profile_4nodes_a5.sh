#!/usr/bin/env bash
set -euo pipefail

action=${1:-check}
precision=${2:-bf16}
preset=${4:-checkpoint}
case "$action" in
    run|check) ;;
    *) echo "Usage: $0 {check|run} {bf16|w4a8} [run-id] [checkpoint|benchmark|benchmark-profile]" >&2; exit 2 ;;
esac
case "$precision" in
    bf16|w4a8) ;;
    *) echo "Invalid precision: $precision" >&2; exit 2 ;;
esac

if (( $# > 4 )) || [[ "$action" == run && $# -lt 3 ]]; then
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
export MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR to the head training-network IP}"
export RAY_PORT="${RAY_PORT:-4578}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-data0.172}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}"
export KIMI_PRECISION="$precision"
export KIMI_BENCH_RESPONSE_LENGTH=2048 KIMI_BENCH_IGNORE_EOS=true
export VERL_RESUME_MODE=disable VERL_RESUME_FROM_PATH=""
export KIMI_PROFILE_PRESET="$preset"
export KIMI_PROFILE_PACKAGE="$package"

case "$preset" in
    checkpoint)
        export KIMI_IPC_BUCKET_MB=1024
        export VERL_TOTAL_TRAINING_STEPS=10 VERL_SAVE_FREQ=10 VERL_SAVE_ROLLOUT=true
        export VERL_RUN_NAME="kimi_k3_profile_${run_id}_$precision"
        export KIMI_PROFILE_OUTPUT="${KIMI_PROFILE_ROOT:-$root/verl/logs/kimi_k3_profile_runs}/$run_id/$precision"
        ray_prefix=k3p
        ;;
    benchmark|benchmark-profile)
        export KIMI_IPC_BUCKET_MB=4096
        export VERL_KIMI_ACTOR_MAX_TOKENS=4608 VERL_KIMI_REF_MAX_TOKENS=3072 VERL_KIMI_MLP_CHUNK_TOKENS=256
        export ROLLOUT_TP=8 ROLLOUT_DP=1 TURBO_EFSDP_SIZE=2
        export VERL_VLLM_MAX_NUM_SEQS=64 VLLM_KV_CACHE_LAYOUT=BLNHC VLLM_ASCEND_ENABLE_FLASHCOMM=1
        export VERL_TOTAL_TRAINING_STEPS=3 VERL_SAVE_FREQ=-1 VERL_SAVE_ROLLOUT=false
        export VERL_RUN_NAME="kimi_k3_${preset//-/_}_${run_id}_$precision"
        export KIMI_PROFILE_OUTPUT="${KIMI_PROFILE_ROOT:-$root/verl/logs/kimi_k3_perf_runs}/$run_id/$preset/$precision"
        ray_prefix=k3b
        if [[ "$preset" == benchmark-profile ]]; then
            ray_prefix=k3s
        fi
        ;;
    *) echo "Unknown Kimi A5 preset $preset" >&2; exit 2 ;;
esac

export KIMI_PROFILE_RAY_DIR="/tmp/$ray_prefix-$run_id-$precision"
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
