"""Measure launch-to-target wall time with the real AHC072 PPO workload."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="contests/ahc-072/configs/ppo_bc_candidate_motion_distance_returns_4096.toml",
    )
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5_000_000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    command = [
        sys.executable,
        "-u",
        "-m",
        "ahcrl.contests.ahc072.train_ppo",
        "--config",
        args.config,
        "--init-checkpoint",
        str(args.init_checkpoint),
        "--total-steps",
        str(args.steps),
        "--artifact-dir",
        str(args.output),
        "--no-wandb-enabled",
        "--no-eval-enabled",
    ]
    if args.profile:
        command += ["--timing-log-interval", "1"]
    print(" ".join(command), flush=True)
    started = time.perf_counter()
    with (args.output / "stdout.log").open("w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    wall_seconds = time.perf_counter() - started
    if result.returncode:
        raise SystemExit(f"PPO exited with {result.returncode}; see {args.output / 'stdout.log'}")
    metrics_path = next(args.output.glob("run_*/metrics.jsonl"))
    metrics = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    final = metrics[-1]
    steps = final["summary/cumulative_env_steps"]
    report = {
        "command": command,
        "target_steps": args.steps,
        "steps": steps,
        "torch_version": version("torch"),
        "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        "launch_to_exit_seconds": wall_seconds,
        "launch_to_exit_fps": steps / wall_seconds,
        "main_to_steps_seconds": final["timing/steps_wall_seconds"],
        "steady_iteration_fps": [row["timing/iteration_fps"] for row in metrics[1:]],
        "minibatch_counts": [row.get("train/minibatch_count") for row in metrics],
        "trust_region_stops": [row["train/trust_region_stop_count"] for row in metrics],
        "profile_synchronization": args.profile,
        "metrics": str(metrics_path),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
