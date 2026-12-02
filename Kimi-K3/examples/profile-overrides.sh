#!/usr/bin/env bash

KIMI_PROFILE_OVERRIDES=(
    global_profiler.tool=npu
    'global_profiler.steps=[2,5]'
    global_profiler.profile_continuous_steps=False
    "global_profiler.save_path=$KIMI_PROFILE_OUTPUT/profiling"
    'actor_rollout_ref.actor.checkpoint.save_contents=[model]'
    'actor_rollout_ref.actor.checkpoint.load_contents=[model]'
    actor_rollout_ref.actor.checkpoint.async_save=False
)

for role in actor ref rollout; do
    profiler="actor_rollout_ref.$role.profiler"
    KIMI_PROFILE_OVERRIDES+=(
        "$profiler.tool=npu"
        "$profiler.enable=True"
        "$profiler.all_ranks=False"
        "$profiler.ranks=[0]"
        "$profiler.tool_config.npu.discrete=True"
        "$profiler.tool_config.npu.contents=[npu,cpu]"
        "$profiler.tool_config.npu.analysis=False"
    )
done

KIMI_PROFILE_OVERRIDES+=(
    actor_rollout_ref.actor.profiler.tool_config.npu.level=level0
    actor_rollout_ref.ref.profiler.tool_config.npu.level=level0
    actor_rollout_ref.rollout.profiler.tool_config.npu.profile_token_start=30
    actor_rollout_ref.rollout.profiler.tool_config.npu.profile_token_end=60
)
