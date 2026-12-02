#!/usr/bin/env python3
"""Compose the launch command with Hydra without importing verl, Ray, Torch or torch_npu."""
from hashlib import sha256
from pathlib import Path
import json
import os
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

config_dir = str(Path(sys.argv[1]).resolve(strict=True))
with initialize_config_dir(config_dir=config_dir, version_base=None):
    cfg = compose(config_name="ppo_trainer", overrides=sys.argv[2:])

def require(path, expected):
    result = OmegaConf.select(cfg, path)
    if OmegaConf.is_config(result):
        result = OmegaConf.to_container(result, resolve=True)
    if result != expected:
        raise ValueError(f"{path}: expected {expected!r}, received {result!r}")

actor = "actor_rollout_ref.actor"
rollout = "actor_rollout_ref.rollout"
ref = "actor_rollout_ref.ref"
shared = os.environ["KIMI_PROFILE_OUTPUT"]
precision = os.environ["KIMI_PRECISION"]
settings = {
    "trainer.nnodes": 4,
    "trainer.n_gpus_per_node": 8,
    "trainer.total_training_steps": 10,
    "trainer.save_freq": 10,
    "trainer.resume_mode": "disable",
    "trainer.default_local_dir": shared + "/checkpoints",
    "algorithm.adv_estimator": "grpo",
    "algorithm.use_kl_in_reward": False,
    "data.train_batch_size": 16,
    "data.max_prompt_length": 1024,
    "data.max_response_length": 2048,
    "data.seed": 42,
    "data.shuffle": False,
    f"{actor}.data_loader_seed": 42,
    f"{actor}.optim.lr": 1e-6,
    f"{actor}.fsdp_config.turbo_config.distributed.expert_parallel_size": 8,
    f"{actor}.fsdp_config.turbo_config.distributed.expert_fully_shard_parallel_size": 2,
    f"{actor}.checkpoint.save_contents": ["model"],
    f"{actor}.checkpoint.async_save": False,
    f"{rollout}.seed": 42,
    f"{rollout}.ignore_eos": True,
    f"{rollout}.n": 4,
    f"{rollout}.temperature": 1.0,
    f"{rollout}.top_k": -1,
    f"{rollout}.top_p": 1.0,
    f"{rollout}.tensor_model_parallel_size": 8,
    f"{rollout}.data_parallel_size": 1,
    f"{rollout}.enforce_eager": False,
    f"{rollout}.checkpoint_engine.update_weights_bucket_megabytes": 1024,
    f"{rollout}.quantization.method": None if precision == "bf16" else "ascend",
    "global_profiler.tool": "npu",
    "global_profiler.steps": [2, 5],
    "global_profiler.profile_continuous_steps": False,
    "global_profiler.save_path": shared + "/profiling",
    f"{rollout}.profiler.tool_config.npu.profile_token_start": 30,
    f"{rollout}.profiler.tool_config.npu.profile_token_end": 60,
}
for role in (actor, ref, rollout):
    for key, value in {
        "tool": "npu", "enable": True, "all_ranks": False, "ranks": [0],
        "save_path": settings["global_profiler.save_path"],
        "tool_config.npu.discrete": True, "tool_config.npu.contents": ["npu", "cpu"],
        "tool_config.npu.analysis": False,
    }.items():
        settings[f"{role}.profiler.{key}"] = value

for path, value in settings.items():
    require(path, value)
for role in (actor, ref):
    plan = f"{role}.fsdp_config.turbo_config.quantization.quantization_plan"
    if precision == "w4a8":
        for key, value in {
            "quant_recipe": "mxfp8", "quant_format": "W4A8", "block_size": 32,
            "enable_fsdp_low_precision_all_gather": True,
            "fsdp_low_precision_all_gather_mode": "on-demand", "quant_gmm": True,
        }.items():
            require(f"{plan}.{key}", value)
    else:
        require(plan, None)

# Check the entire composed config across the two precisions while projecting
# away only the allowed precision switches and experiment identities.
common = OmegaConf.to_container(cfg, resolve=False)
stack = common["actor_rollout_ref"]
for role in ("actor", "ref"):
    stack[role]["fsdp_config"]["turbo_config"].pop("quantization", None)
stack["model"].pop("path")
stack["rollout"]["quantization"].pop("method")
stack["rollout"]["trace"].pop("experiment_name")
stack["rollout"]["prometheus"].pop("served_model_name")
common["global_profiler"].pop("save_path")
for key in ("default_local_dir", "experiment_name", "rollout_data_dir"):
    common["trainer"].pop(key)
env = common["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
for key in (
    "KIMI_PRECISION", "KIMI_MODEL_VIEW", "KIMI_PROFILE_OUTPUT", "KIMI_PROFILE_RAY_DIR",
    "KIMI_SHARED_TRAIN_LOG_DIR", "VERL_CHECKPOINT_DIR", "VERL_EXPERIMENT_NAME",
    "VERL_ROLLOUT_DATA_DIR", "VERL_RUN_NAME",
):
    env.pop(key, None)
for module in ("verl", "ray", "torch", "torch_npu", "vllm"):
    if module in sys.modules:
        raise RuntimeError(f"Configuration verification imported {module}")

print(json.dumps({
    "precision": precision, "network": os.environ["HCCL_SOCKET_IFNAME"],
    "master": os.environ["MASTER_ADDR"], "ray_port": int(os.environ["RAY_PORT"]),
    "steps": settings["trainer.total_training_steps"], "profile_steps": settings["global_profiler.steps"],
    "save_freq": settings["trainer.save_freq"],
    "ipc_mib": settings[f"{rollout}.checkpoint_engine.update_weights_bucket_megabytes"],
    "common_sha256": sha256(json.dumps(common, sort_keys=True, ensure_ascii=True).encode()).hexdigest(),
}))
