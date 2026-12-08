#!/usr/bin/env python3
"""Compose the launch command without importing the training or device stacks."""

import json
import os
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir


def main():
    # The launcher runs Python in isolated mode, which omits the script directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from config_audit import audit_config

    config_dir = str(Path(sys.argv[1]).resolve(strict=True))
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=sys.argv[2:])
    summary = audit_config(
        cfg,
        os.environ["KIMI_PRECISION"],
        os.environ.get("KIMI_PROFILE_PRESET", "checkpoint"),
        os.environ["KIMI_PROFILE_OUTPUT"],
        os.environ["KIMI_MODEL_VIEW"],
    )
    for module in ("verl", "ray", "torch", "torch_npu", "vllm"):
        if module in sys.modules:
            raise RuntimeError(f"Configuration verification imported {module}")
    summary.update(
        network=os.environ["HCCL_SOCKET_IFNAME"],
        master=os.environ["MASTER_ADDR"],
        ray_port=int(os.environ["RAY_PORT"]),
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
