"""Choose a screened AHC061 token model and run a matched gamma comparison."""

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
import time
from pathlib import Path

CONFIG = Path("contests/ahc-061/configs/ppo_rope_tokens.toml")
UPDATE_STEPS = 1024 * 100


def train(
    output_dir: Path, candidate: dict, label: str, gamma: float, steps: int
) -> tuple[Path, list[float], str | None]:
    artifact_dir = output_dir / label
    if list(artifact_dir.glob("run_*")):
        raise RuntimeError(f"Existing run in {artifact_dir}; check it before restarting")
    command = [
        sys.executable,
        "-u",
        "-m",
        "ahcrl.contests.ahc061.train_ppo",
        "--config",
        str(CONFIG),
        "--artifact-dir",
        str(artifact_dir),
        "--model-channels",
        str(candidate["width"]),
        "--model-blocks",
        str(candidate["layers"]),
        "--model-token-heads",
        str(candidate["heads"]),
        "--gamma",
        str(gamma),
        "--total-steps",
        str(steps),
        "--wandb-name",
        f"ahc061-rope-{output_dir.name}-{label}",
    ]
    if label == "calibration":
        command.append("--no-eval-enabled")
    times: list[float] = []
    wandb_url = None
    with (output_dir / f"{label}.log").open("x") as output:
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                output.write(line)
                output.flush()
                print(line, end="", flush=True)
                if match := re.search(r"https://wandb\.ai/[^\s]+/runs/[^\s]+", line):
                    wandb_url = match.group()
                if re.match(r"^update=\d+ step=\d+ fps=", line):
                    times.append(time.monotonic())
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
    (run_dir,) = artifact_dir.glob("run_*")
    return run_dir, times, wandb_url


def evaluate(checkpoint: Path) -> dict:
    command = [
        sys.executable,
        "-m",
        "ahcrl.contests.ahc061.evaluate",
        str(checkpoint),
        "--seed-start",
        "1000",
        "--num-seeds",
        "200",
        "--pf-particles",
        "64",
    ]
    result = subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE)
    return json.loads(result.stdout.splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True, help="Directory containing pilot/")
    parser.add_argument("--baseline", type=Path, required=True, help="Baseline checkpoint")
    parser.add_argument("--deadline", type=dt.datetime.fromisoformat)
    args = parser.parse_args()
    if args.deadline is not None and args.deadline.tzinfo is None:
        parser.error("--deadline requires an ISO 8601 timestamp with a timezone")
    output_dir = args.output
    candidates = json.loads((output_dir / "pilot/pilot_results.json").read_text())
    if len(candidates) != 5:
        raise RuntimeError(f"Expected five completed pilot runs, got {len(candidates)}")
    best_score = max(row["greedy"] for row in candidates)
    shortlist = [row for row in candidates if row["greedy"] >= 0.97 * best_score]
    selected = max(shortlist, key=lambda row: row["update_samples_per_second"])
    print(f"Selected {selected}", flush=True)
    metadata = {"selected": selected, "selection": "fastest within 3% of best pilot greedy"}
    calibration_steps = 10 * UPDATE_STEPS
    steps = 200_000_000
    if args.deadline is not None:
        _, times, _ = train(output_dir, selected, "calibration", 0.99, calibration_steps)
        if len(times) != 10:
            raise RuntimeError(f"Expected 10 calibration updates, got {len(times)}")
        fps = 5 * UPDATE_STEPS / (times[-1] - times[-6])
        remaining = (args.deadline - dt.datetime.now(dt.UTC)).total_seconds()
        steps = min(200_000_000, int(remaining * fps * 0.9 / 2 / UPDATE_STEPS) * UPDATE_STEPS)
        if steps <= 0:
            raise RuntimeError(
                f"No time remaining for the matched gamma comparison at {fps:.0f} steps/s"
            )
        metadata["calibration_fps"] = fps
    metadata["total_steps_per_gamma"] = steps
    (output_dir / "budget.json").write_text(json.dumps(metadata, indent=2))
    print(f"Matched budget: {steps:,} steps per gamma", flush=True)
    results = {}
    for gamma, label in ((0.99, "g099"), (1.0, "g100")):
        run_dir, _, wandb_url = train(output_dir, selected, label, gamma, steps)
        if wandb_url is None:
            raise RuntimeError(f"No W&B run URL in {output_dir / f'{label}.log'}")
        results[label] = {
            "gamma": gamma,
            "checkpoint": str(run_dir / "checkpoint_latest.pt"),
            "wandb_url": wandb_url,
        }
        (output_dir / "trained_runs.json").write_text(json.dumps(results, indent=2))
    for row in results.values():
        row["held_out"] = evaluate(Path(row["checkpoint"]))
    results["r3"] = evaluate(args.baseline)
    (output_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
