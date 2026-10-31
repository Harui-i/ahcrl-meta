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

from .encoder import FINISH_ACTION, GROUP_ACTIONS, GROUPS, OBSERVATION_NAMES, PAPERS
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
    return {key: config[key] for key in ("paper_design", "shaping_coef", "max_moves_per_order")}


def baseline_actions(obs: dict[str, np.ndarray]) -> np.ndarray:
    papers, order, targets = (obs[name] for name in OBSERVATION_NAMES[:3])
    actions = np.full(len(papers), FINISH_ACTION, dtype=np.int64)
    for b in range(len(papers)):
        candidates = []
        wrong = []
        for g in range(GROUPS):
            covered = 0
            for k in order[b, g]:
                code = int(papers[b, g, k])
                opaque = 15 if code < 16 else 0 if code == 24 else 1 << ((code - 16) // 2)
                black = (
                    code
                    if code < 16
                    else 0
                    if code == 24
                    else ((code - 16) % 2) << ((code - 16) // 2)
                )
                exposed = opaque & ~covered
                if exposed:
                    if k < 4:
                        candidates.append((g, int(k)))
                    if (black ^ int(targets[b, g])) & exposed:
                        wrong.append((g, int(k)))
                covered |= opaque
        available = candidates or wrong
        if available:
            g, k = available[0]
            actions[b] = g * GROUP_ACTIONS + k * PAPERS + PAPERS - 1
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
    array = np.asarray(list(counts.values()))
    details = {
        "eval/mistakes_mean": float(array[:, 0].mean()),
        "eval/moves_mean": float(array[:, 1].mean()),
        "eval/inference_calls_mean": float(array[:, 3].mean()),
        "eval/inference_seconds": inference_seconds,
        "eval/env_seconds": env_seconds,
        "seed_counts": [
            {"seed": s, "mistakes": c[0], "moves": c[1], "orders": c[2], "inference_calls": c[3]}
            for s, c in sorted(counts.items())
        ],
    }
    return result, details


def main() -> None:
    from ahcrl.training import write_visualizer_artifacts

    from .train_ppo import DEFAULT_CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--paper-design", choices=("basic", "frequent_four"))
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
    if args.paper_design:
        config["paper_design"] = args.paper_design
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
