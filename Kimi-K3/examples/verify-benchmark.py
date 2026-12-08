#!/usr/bin/env python3
"""Validate a completed Kimi A5 benchmark and summarize steps two and three."""

import json
import math
import os
import re
import sys
from pathlib import Path

from config_audit import audit_config
from omegaconf import OmegaConf

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
FIELD = re.compile(r"(?:^|\s)([A-Za-z0-9_./-]+):\s*(" + NUMBER + r")(?=\s|$)")
TIMINGS = ("step", "gen", "old_log_prob", "ref", "adv", "update_actor", "update_weights")
METRICS = (
    *(f"timing_s/{stage}" for stage in TIMINGS),
    "perf/throughput",
    "perf/total_num_tokens",
    "critic/rewards/mean",
    "response_length/min",
    "response_length/mean",
    "response_length/max",
    "response/aborted_ratio",
    "training/rollout_probs_diff_valid",
    "training/rollout_logprobs_diff_mean",
    "training/rollout_probs_diff_mean",
    "training/rollout_actor_probs_pearson_corr",
)


def parse_training_log(path: Path) -> dict:
    """Read complete step records and check the fixed-length timing workload."""
    steps = {}
    with path.open(encoding="utf-8", errors="replace") as source:
        for line in source:
            if "training/global_step:" not in line:
                continue
            fields = dict(FIELD.findall(ANSI.sub("", line)))
            step = int(fields["training/global_step"])
            if step != len(steps) + 1 or step > 3:
                raise ValueError(f"Unexpected step {step} after {list(steps)}")
            if missing := set(METRICS) - fields.keys():
                raise ValueError(f"Step {step} has missing or non-numeric fields {sorted(missing)}")
            for key in ("timing_s/save_checkpoint", "timing_s/testing"):
                if float(fields.get(key, 0)) > 0:
                    raise ValueError(f"Unexpected timed work in benchmark step {step} for {key}")
            metrics = {key: float(fields[key]) for key in METRICS}
            if not all(map(math.isfinite, metrics.values())):
                raise ValueError(f"Step {step} has a non-finite number")
            if any(metrics[f"timing_s/{stage}"] <= 0 for stage in TIMINGS):
                raise ValueError(f"Step {step} has a non-positive stage time")
            if any(metrics[f"response_length/{stat}"] != 2048 for stat in ("min", "mean", "max")):
                raise ValueError(f"Step {step} did not generate fixed 2048-token responses")
            if metrics["response/aborted_ratio"] or metrics["training/rollout_probs_diff_valid"] != 1:
                raise ValueError(f"Step {step} has aborted responses or invalid consistency metrics")
            expected_tps = metrics["perf/total_num_tokens"] / (32 * metrics["timing_s/step"])
            if expected_tps <= 0 or not math.isclose(metrics["perf/throughput"], expected_tps, rel_tol=0.005):
                raise ValueError(f"Step {step} throughput disagrees with its token count and wall time")
            steps[step] = metrics
    if list(steps) != [1, 2, 3]:
        raise ValueError(f"Incomplete benchmark with steps {list(steps)}")
    return {
        "last_step": 3,
        "timed_steps": [2, 3],
        "raw_log": path.name,
        "steps": steps,
        "means": {key: (steps[2][key] + steps[3][key]) / 2 for key in METRICS},
    }


def raw_profile_samples(output: Path) -> dict:
    """Locate one nonempty raw capture for each role at step two."""
    profile = output / "profiling"
    patterns = {
        role: f"step_2/{role}/*_ascend_pt"
        for role in ("actor_compute_log_prob", "ref_compute_log_prob", "actor_update")
    }
    patterns["rollout"] = "agent_loop_rollout_replica_0/step_2_*_rank0_*_ascend_pt"
    samples = {}
    for role, pattern in patterns.items():
        for candidate in sorted(profile.glob(pattern)):
            if any(child.is_file() and child.stat().st_size for child in candidate.rglob("*")):
                if any((candidate / "ASCEND_PROFILER_OUTPUT").glob("*")):
                    raise ValueError(f"Unexpected analysis output in the raw capture {candidate}")
                samples[role] = candidate.relative_to(output).as_posix()
                break
        if role not in samples:
            raise ValueError(f"Missing step-two capture for {role} in {profile}")
    return samples


def main(output: Path) -> None:
    preset = os.environ["KIMI_PROFILE_PRESET"]
    precision = os.environ["KIMI_PRECISION"]
    if preset not in {"benchmark", "benchmark-profile"} or output.name != precision or output.parent.name != preset:
        raise ValueError(f"Unexpected benchmark output directory {output}")
    if any((output / "checkpoints").glob("global_step_*")):
        raise ValueError("Benchmark produced checkpoint artifacts")
    (log,) = output.glob("*.log")
    summary = parse_training_log(log)
    config = OmegaConf.load(output / "hydra" / ".hydra" / "config.yaml")
    summary.update(audit_config(config, precision, preset, output.as_posix(), os.environ["KIMI_MODEL_VIEW"]))
    if preset == "benchmark-profile":
        summary["profile_samples"] = raw_profile_samples(output)
    elif (output / "profiling").exists():
        raise ValueError("Formal timing run produced profiling artifacts")

    summary["run_id"] = output.parent.parent.name
    result = output / "verified-results.json"
    temp = result.with_suffix(".tmp")
    with temp.open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
        file.write("\n")
    os.replace(temp, result)
    print(json.dumps({"verified": str(result), "means": summary["means"]}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
