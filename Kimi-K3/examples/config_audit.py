"""Check the composed or saved Hydra configuration for a Kimi A5 run."""

import json
from hashlib import sha256

from omegaconf import DictConfig, OmegaConf


def audit_config(cfg: DictConfig, precision: str, preset: str, output: str, model_view: str) -> dict:
    """Validate the selected preset and fingerprint the shared high/low settings."""
    steps, save_freq, profile_steps, ipc_mib = {
        "checkpoint": (10, 10, [2, 5], 1024),
        "benchmark": (3, -1, [], 4096),
        "benchmark-profile": (3, -1, [2], 4096),
    }[preset]
    benchmark = preset != "checkpoint"
    if precision not in {"bf16", "w4a8"}:
        raise ValueError(f"Unknown Kimi precision {precision!r}")

    actor = "actor_rollout_ref.actor"
    rollout = "actor_rollout_ref.rollout"
    ref = "actor_rollout_ref.ref"
    runtime = "ray_kwargs.ray_init.runtime_env.env_vars"
    settings = {
        "trainer.nnodes": 4,
        "trainer.n_gpus_per_node": 8,
        "trainer.total_training_steps": steps,
        "trainer.save_freq": save_freq,
        "trainer.test_freq": -1,
        "trainer.val_before_train": False,
        "trainer.resume_mode": "disable",
        "trainer.default_local_dir": output + "/checkpoints",
        "trainer.rollout_data_dir": None if benchmark else output + "/rollout_dump",
        "algorithm.adv_estimator": "grpo",
        "algorithm.use_kl_in_reward": False,
        "data.train_batch_size": 16,
        "data.max_prompt_length": 1024,
        "data.max_response_length": 2048,
        "data.seed": 42,
        "data.shuffle": False,
        "actor_rollout_ref.model.path": model_view,
        f"{actor}.data_loader_seed": 42,
        f"{actor}.optim.lr": 1e-6,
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
        f"{rollout}.expert_parallel_size": 8,
        f"{rollout}.enforce_eager": False,
        f"{rollout}.checkpoint_engine.update_weights_bucket_megabytes": ipc_mib,
        f"{rollout}.quantization.method": None if precision == "bf16" else "ascend",
        "global_profiler.steps": profile_steps,
    }
    if benchmark:
        settings.update(
            {
                f"{actor}.ppo_max_token_len_per_gpu": 4608,
                f"{rollout}.log_prob_max_token_len_per_gpu": 4608,
                f"{ref}.log_prob_max_token_len_per_gpu": 3072,
                f"{rollout}.max_num_seqs": 64,
                f"{rollout}.engine_kwargs.vllm.compilation_config.max_cudagraph_capture_size": 64,
                f"{rollout}.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64],
                f"{rollout}.engine_kwargs.vllm.additional_config.enable_flashcomm1": 1,
                f"{runtime}.VERL_KIMI_MLP_CHUNK_TOKENS": "256",
                f"{runtime}.VLLM_KV_CACHE_LAYOUT": "BLNHC",
            }
        )

    for role in (actor, ref, rollout):
        settings[f"{role}.profiler.enable"] = bool(profile_steps)
    if profile_steps:
        profile_dir = output + "/profiling"
        contents = ["npu", "cpu", "stack"] if benchmark else ["npu", "cpu"]
        settings.update(
            {
                "global_profiler.tool": "npu",
                "global_profiler.profile_continuous_steps": False,
                "global_profiler.save_path": profile_dir,
                f"{rollout}.profiler.tool_config.npu.profile_token_start": 30,
                f"{rollout}.profiler.tool_config.npu.profile_token_end": 60,
            }
        )
        for role in (actor, ref, rollout):
            for key, value in {
                "tool": "npu",
                "all_ranks": False,
                "ranks": [0],
                "save_path": profile_dir,
                "tool_config.npu.discrete": True,
                "tool_config.npu.contents": contents,
                "tool_config.npu.analysis": False,
            }.items():
                settings[f"{role}.profiler.{key}"] = value

    for role in (actor, ref):
        distributed = f"{role}.fsdp_config.turbo_config.distributed"
        settings[f"{distributed}.expert_parallel_size"] = 8
        settings[f"{distributed}.expert_fully_shard_parallel_size"] = 2
        settings[f"{distributed}.ep_plan.efsdp_shard_placements"] = [["gate_up_proj", 0], ["down_proj", 0]]
        plan = f"{role}.fsdp_config.turbo_config.quantization.quantization_plan"
        if precision == "w4a8":
            for key, value in {
                "quant_recipe": "mxfp8",
                "quant_format": "W4A8",
                "block_size": 32,
                "converters": ["quantize.moe.mx"],
                "quant_apply_modules": ["language_model.model.layers.{*}"],
                "quant_ignored_modules": [
                    "language_model.model.layers.{*}.block_sparse_moe.shared_experts",
                    "language_model.model.layers.{*}.block_sparse_moe.shared_experts.*",
                ],
                "enable_fsdp_low_precision_all_gather": True,
                "fsdp_low_precision_all_gather_mode": "on-demand",
                "quant_gmm": True,
            }.items():
                settings[f"{plan}.{key}"] = value
        else:
            settings[plan] = None

    for path, expected in settings.items():
        result = OmegaConf.select(cfg, path)
        if OmegaConf.is_config(result):
            result = OmegaConf.to_container(result, resolve=True)
        if result != expected:
            raise ValueError(f"{path}: expected {expected!r}, received {result!r}")

    # Compare the full unresolved configuration after removing experiment
    # identities and the precision-specific model view and quantization.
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
        "KIMI_PRECISION",
        "KIMI_MODEL_VIEW",
        "KIMI_PROFILE_OUTPUT",
        "KIMI_PROFILE_RAY_DIR",
        "KIMI_SHARED_TRAIN_LOG_DIR",
        "VERL_CHECKPOINT_DIR",
        "VERL_EXPERIMENT_NAME",
        "VERL_ROLLOUT_DATA_DIR",
        "VERL_RUN_NAME",
    ):
        env.pop(key, None)
    return {
        "precision": precision,
        "preset": preset,
        "steps": steps,
        "profile_steps": profile_steps,
        "save_freq": save_freq,
        "ipc_mib": ipc_mib,
        "common_sha256": sha256(json.dumps(common, sort_keys=True, ensure_ascii=True).encode()).hexdigest(),
    }
