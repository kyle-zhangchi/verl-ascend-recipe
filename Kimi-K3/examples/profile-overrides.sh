#!/usr/bin/env bash

KIMI_PROFILE_OVERRIDES=(
    'actor_rollout_ref.actor.checkpoint.save_contents=[model]'
    'actor_rollout_ref.actor.checkpoint.load_contents=[model]'
    actor_rollout_ref.actor.checkpoint.async_save=False
)

case "${KIMI_PROFILE_PRESET:-checkpoint}" in
    benchmark)
        KIMI_PROFILE_OVERRIDES+=(
            'global_profiler.steps=[]'
            actor_rollout_ref.actor.profiler.enable=False
            actor_rollout_ref.ref.profiler.enable=False
            actor_rollout_ref.rollout.profiler.enable=False
        )
        return
        ;;
    benchmark-profile)
        profile_steps='[2]'
        profile_contents='[npu,cpu,stack]'
        ;;
    checkpoint)
        profile_steps='[2,5]'
        profile_contents='[npu,cpu]'
        ;;
    *) echo "Unknown Kimi A5 preset $KIMI_PROFILE_PRESET" >&2; return 2 ;;
esac

KIMI_PROFILE_OVERRIDES+=(
    global_profiler.tool=npu
    "global_profiler.steps=$profile_steps"
    global_profiler.profile_continuous_steps=False
    "global_profiler.save_path=$KIMI_PROFILE_OUTPUT/profiling"
)

for role in actor ref rollout; do
    profiler="actor_rollout_ref.$role.profiler"
    KIMI_PROFILE_OVERRIDES+=(
        "$profiler.tool=npu"
        "$profiler.enable=True"
        "$profiler.all_ranks=False"
        "$profiler.ranks=[0]"
        "$profiler.tool_config.npu.discrete=True"
        "$profiler.tool_config.npu.contents=$profile_contents"
        "$profiler.tool_config.npu.analysis=False"
    )
done

KIMI_PROFILE_OVERRIDES+=(
    actor_rollout_ref.actor.profiler.tool_config.npu.level=level0
    actor_rollout_ref.ref.profiler.tool_config.npu.level=level0
    actor_rollout_ref.rollout.profiler.tool_config.npu.profile_token_start=30
    actor_rollout_ref.rollout.profiler.tool_config.npu.profile_token_end=60
)
