"""Fixed-seed policy/baseline evaluation, with official visualizer artifacts."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from ahcrl.envs import RustVecEnv, cargo_server_command
from ahcrl.envs.rust_vec_env import StepResult
from ahcrl.training import FixedSeedEvaluation, evaluate_fixed_seeds

from .encoder import FINISH_ACTION, OBSERVATION_NAMES, PAPERS
from .inference import NNUEInference
from .model import Policy, PPOModel, validate_checkpoint

ROOT = Path(__file__).resolve().parents[4]
MANIFEST = ROOT / "contests/ahc-074/rl-tools/Cargo.toml"
Observation = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def observation_tensors(obs: dict[str, np.ndarray], device: torch.device) -> Observation:
    # IPC arrays are overwritten by the next step. Own all tensors even on CPU.
    return cast(
        Observation, tuple(torch.tensor(obs[name], device=device) for name in OBSERVATION_NAMES)
    )


def make_env(
    config: dict[str, Any],
    count: int,
    seed: int,
    stride: int = 1,
) -> RustVecEnv:
    return RustVecEnv(
        cargo_server_command(MANIFEST),
        count,
        config=env_config(config),
        workers=config["env_workers"],
        seed_start=seed,
        seed_stride=stride,
        cwd=ROOT,
    )


def env_config(config: dict[str, Any]) -> dict[str, Any]:
    return {
        key: config[key]
        for key in ("design_iterations", "design_beam_depth", "shaping_coef", "max_moves_per_order")
    }


def baseline_actions(obs: dict[str, np.ndarray]) -> np.ndarray:
    order, targets = obs["order"], obs["target"]
    actions = np.full(len(order), FINISH_ACTION, dtype=np.int64)
    for b in range(len(order)):
        for g in (int(obs["group"][b, 0]),):
            covered = 0
            for paper in order[b, g]:
                k = int(paper)
                opaque = min(255, (1 << (k + 1)) - 1)
                black = (1 << k) - 1
                exposed = opaque & ~covered
                if (black ^ int(targets[b, g])) & exposed:
                    actions[b] = k * PAPERS + PAPERS - 1
                    break
                covered |= opaque
            if actions[b] != FINISH_ACTION:
                break
    return actions


@torch.no_grad()
def evaluate(
    config: dict[str, Any],
    policy: Policy | None,
    device: torch.device,
    *,
    baseline: bool = False,
) -> tuple[FixedSeedEvaluation, dict[str, Any]]:
    counts: dict[int, list[int]] = {}
    runtime = (
        None if policy is None else NNUEInference(policy, compile=config.get("compile", False))
    )
    inference_seconds = 0.0
    env_seconds = 0.0

    class MeasuredEnv(RustVecEnv):
        def step_mask(self, active: np.ndarray, actions: np.ndarray) -> StepResult:
            nonlocal env_seconds
            start = time.perf_counter()
            result = super().step_mask(active, actions)
            env_seconds += time.perf_counter() - start
            for i in np.flatnonzero(active & result.done):
                counts[self.eval_seed + int(i) * self.eval_stride] = result.metrics["counts"][
                    i
                ].tolist()
            return result

        eval_seed: int
        eval_stride: int

    def factory(count: int, seed: int, stride: int) -> MeasuredEnv:
        env = MeasuredEnv(
            cargo_server_command(MANIFEST),
            count,
            config=env_config(config),
            workers=config["env_workers"],
            seed_start=seed,
            seed_stride=stride,
            cwd=ROOT,
        )
        env.eval_seed, env.eval_stride = seed, stride
        return env

    def select(obs: dict[str, np.ndarray], active: np.ndarray, seeds: np.ndarray) -> np.ndarray:
        nonlocal inference_seconds
        del seeds
        start = time.perf_counter()
        if baseline:
            chosen = baseline_actions(obs)
        else:
            assert runtime is not None
            chosen = (
                runtime.sample(
                    *observation_tensors(obs, device), temperature=config["eval_temperature"]
                )[0]
                .cpu()
                .numpy()
            )
        actions = np.full(len(active), FINISH_ACTION, dtype=np.int64)
        actions[active] = chosen[active]
        inference_seconds += time.perf_counter() - start
        return actions

    with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
        torch.manual_seed(config["eval_seed_start"])
        result = evaluate_fixed_seeds(
            make_env=factory,
            action_selector=select,
            seed_start=config["eval_seed_start"],
            seed_num=config["eval_seed_num"],
            seed_stride=config["eval_seed_stride"],
            num_envs=config["eval_num_envs"],
            collect_visualizer_data=True,
        )
    details = {
        **evaluation_order_metrics(list(counts.values())),
        "eval/inference_seconds": inference_seconds,
        "eval/env_seconds": env_seconds,
        "seed_counts": [
            {"seed": s, "mistakes": c[0], "moves": c[1], "orders": c[2], "inference_calls": c[3]}
            for s, c in sorted(counts.items())
        ],
    }
    return result, details


def evaluation_order_metrics(counts: list[list[int]]) -> dict[str, float | int]:
    """Per-case statistics; moves/order includes successful and failed orders.

    Environment steps include Finish actions, whereas moves count only actual
    paper rearrangements. Every evaluation case processes all 1024 orders.
    """
    array = np.asarray(counts, dtype=np.float64)
    successes = array[:, 2] - array[:, 0]
    metrics: dict[str, float | int] = {
        "eval/order_count_sum": int(array[:, 2].sum()),
        "eval/order_success_count_sum": int(successes.sum()),
        "eval/env_steps": int(array[:, 3].sum()),
    }
    for name, values in (
        ("mistakes", array[:, 0]),
        ("moves", array[:, 1]),
        ("inference_calls", array[:, 3]),
        ("order_success_count", successes),
        ("order_success_rate", successes / array[:, 2]),
        ("moves_per_order", array[:, 1] / array[:, 2]),
    ):
        for statistic, value in (
            ("mean", values.mean()),
            ("min", values.min()),
            ("max", values.max()),
            ("std", values.std()),
        ):
            metrics[f"eval/{name}_{statistic}"] = float(value)
    return metrics


def main() -> None:
    from ahcrl.training import write_visualizer_artifacts

    from .train_ppo import DEFAULT_CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--design-iterations", type=int)
    parser.add_argument("--design-beam-depth", type=int)
    parser.add_argument("--seed-start", type=int, default=1000000)
    parser.add_argument("--num-seeds", type=int, default=1)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.baseline and args.checkpoint is None:
        parser.error("--checkpoint or --baseline is required")
    if args.temperature < 0 or not np.isfinite(args.temperature):
        parser.error("temperature must be finite and nonnegative")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    config = dict(DEFAULT_CONFIG)
    policy = None
    step = 0
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location=device, weights_only=False)
        validate_checkpoint(saved)
        config.update(saved["config"])
        model = PPOModel(config["model_accumulator_dim"], config["model_hidden_dim"]).to(device)
        model.load_state_dict(saved["model"])
        policy = model.policy.eval()
        step = saved["progress"]["global_step"]
    for key in ("design_iterations", "design_beam_depth"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    config.update(
        eval_seed_start=args.seed_start,
        eval_seed_num=args.num_seeds,
        eval_num_envs=args.num_envs,
        eval_temperature=args.temperature,
    )
    result, details = evaluate(config, policy, device, baseline=args.baseline)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_visualizer_artifacts(args.output_dir, global_step=step, result=result)
    record = {
        "config": config,
        "baseline": args.baseline,
        "summary": result.summary(),
        "elapsed_seconds": result.elapsed_seconds,
        "seed_scores": result.seed_scores,
        **details,
    }
    (args.output_dir / "evaluation.json").write_text(
        json.dumps(record, indent=2, default=str) + "\n"
    )
    print(json.dumps({"summary": result.summary(), **details}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
