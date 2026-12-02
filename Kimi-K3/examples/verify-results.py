#!/usr/bin/env python3
"""Validate the final checkpoint and raw traces after a successful training process."""
import json
from pathlib import Path
import sys

output = Path(sys.argv[1])
checkpoint = output / "checkpoints"
if (checkpoint / "latest_checkpointed_iteration.txt").read_text().strip() != "10":
    raise RuntimeError(f"End-of-training checkpoint marker did not report step 10: {checkpoint}")

actor = checkpoint / "global_step_10" / "actor"
if json.loads((actor / "fsdp_config.json").read_bytes())["world_size"] != 32:
    raise RuntimeError(f"Unexpected checkpoint world size: {actor}")
shards = [actor / f"model_world_size_32_rank_{rank}.pt" for rank in range(32)]
missing = [str(f) for f in shards if not f.is_file() or f.stat().st_size == 0]
if missing:
    raise RuntimeError(f"Missing training weight shards: {missing}")

profile = output / "profiling"
def populated_capture(path):
    return path.is_dir() and any(entry.is_file() and entry.stat().st_size for entry in path.rglob("*"))

for step in (2, 5):
    train = profile / f"step_{step}"
    rollout = profile / "agent_loop_rollout_replica_0"
    for role in ("actor_compute_log_prob", "ref_compute_log_prob", "actor_update"):
        if not populated_capture(train / role):
            raise RuntimeError(f"No step {step} trace for {role}: {train}")
    if not any(populated_capture(p) for p in rollout.glob(f"step_{step}_*")):
        raise RuntimeError(f"No step {step} rollout trace: {rollout}")

summary = {
    "last_step": 10,
    "model_shards": len(shards),
    "weights_bytes": sum(f.stat().st_size for f in shards),
    "profile_steps": [2, 5],
}
with (output / "verified-results.json").open("x", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
    f.write("\n")
print(json.dumps(summary))
