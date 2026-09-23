"""固定問題に対する softmax repeated-sampling の評価。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from ahcrl.envs import RustVecEnv, cargo_server_command
from ahcrl.training import load_initial_model

from .model import PPOModel
from .train_ppo import RL_TOOLS_MANIFEST, _model_observations


def _checkpoint_config(path: Path) -> dict[str, object]:
    config_path = path.parent / "config.json"
    if not config_path.is_file():
        config_path = path.parent.parent / "config.json"
    with config_path.open() as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError(f"checkpoint config must be an object: {config_path}")
    return config


def _config_int(config: dict[str, object], key: str) -> int:
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"checkpoint config {key!r} must be an integer")
    return value


def _config_str(config: dict[str, object], key: str) -> str:
    value = config.get(key)
    if not isinstance(value, str):
        raise ValueError(f"checkpoint config {key!r} must be a string")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="固定 seed ごとの softmax repeated-sampling を測定する"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--num-seeds", type=int, default=100)
    parser.add_argument("--samples-per-seed", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--device")
    parser.add_argument("--model-channels", type=int)
    parser.add_argument("--model-blocks", type=int)
    parser.add_argument("--env-workers", type=int, default=0)
    parser.add_argument("--bootstrap-repetitions", type=int, default=1_000)
    parser.add_argument("--rng-seed", type=int, default=0)
    parser.add_argument("--amp-bf16", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    config = _checkpoint_config(args.checkpoint)
    args.device = args.device or _config_str(config, "device")
    args.model_channels = args.model_channels or _config_int(config, "model_channels")
    args.model_blocks = args.model_blocks or _config_int(config, "model_blocks")
    if args.amp_bf16 is None:
        args.amp_bf16 = bool(config.get("amp_bf16", False))
    if args.num_seeds <= 0 or args.samples_per_seed <= 0:
        parser.error("num-seeds and samples-per-seed must be positive")
    if args.temperature <= 0.0:
        parser.error("temperature must be positive")
    if args.bootstrap_repetitions <= 0:
        parser.error("bootstrap-repetitions must be positive")
    return args


def sample_scores_for_seed(
    env: RustVecEnv,
    model: PPOModel,
    *,
    seed: int,
    device: torch.device,
    temperature: float,
    amp_bf16: bool,
) -> np.ndarray:
    """同一 seed を並列に初期化し、全 trajectory が終わるまで進める。"""
    obs = env.reset(seed, seed_stride=0)
    active = np.ones(env.num_envs, dtype=np.bool_)
    scores = np.zeros(env.num_envs, dtype=np.int64)
    while active.any():
        target, occupied, mask = _model_observations(obs, device)
        with (
            torch.inference_mode(),
            torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=amp_bf16 and device.type == "cuda",
            ),
        ):
            logits = model.policy_logits(target, occupied).float() / temperature
            actions = Categorical(logits=logits.masked_fill(~mask, -1e9)).sample()
        result = env.step_mask(active, actions.cpu().numpy())
        finished = active & result.done
        scores[finished] = result.score[finished]
        active &= ~result.done
        obs = result.obs
    return scores


def _bootstrap_maxima(
    scores: np.ndarray, *, size: int, repetitions: int, generator: np.random.Generator
) -> np.ndarray:
    """メモリ使用量を抑えて、各 seed の best-of-size 標本を作る。"""
    num_seeds, sample_count = scores.shape
    chunks: list[np.ndarray] = []
    remaining = repetitions
    while remaining:
        count = min(remaining, 32)
        indices = generator.integers(sample_count, size=(count, num_seeds, size))
        chunks.append(np.take_along_axis(scores[None], indices, axis=2).max(axis=2))
        remaining -= count
    return np.concatenate(chunks).ravel()


def summary_rows(
    scores: np.ndarray, *, bootstrap_repetitions: int, rng_seed: int
) -> list[dict[str, float | int]]:
    """保存済み score から best-of-N の分布を bootstrap で推定する。"""
    generator = np.random.default_rng(rng_seed)
    sample_count = scores.shape[1]
    sample_sizes: list[int] = []
    size = 1
    while size < sample_count:
        sample_sizes.append(size)
        size *= 2
    sample_sizes.append(sample_count)
    rows: list[dict[str, float | int]] = []
    for size in sample_sizes:
        maxima = _bootstrap_maxima(
            scores, size=size, repetitions=bootstrap_repetitions, generator=generator
        )
        rows.append(
            {
                "samples": size,
                "mean": float(maxima.mean()),
                "std": float(maxima.std()),
                "p10": float(np.quantile(maxima, 0.10)),
                "p50": float(np.quantile(maxima, 0.50)),
                "p90": float(np.quantile(maxima, 0.90)),
                "p99": float(np.quantile(maxima, 0.99)),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    model = PPOModel(args.model_channels, args.model_blocks).to(device)
    load_initial_model(args.checkpoint, model=model, device=device)
    model.eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scores = np.empty((args.num_seeds, args.samples_per_seed), dtype=np.int64)
    with RustVecEnv(
        cargo_server_command(RL_TOOLS_MANIFEST),
        args.samples_per_seed,
        workers=args.env_workers,
        cwd=RL_TOOLS_MANIFEST.parents[3],
    ) as env:
        for offset in range(args.num_seeds):
            seed = args.seed_start + offset
            scores[offset] = sample_scores_for_seed(
                env,
                model,
                seed=seed,
                device=device,
                temperature=args.temperature,
                amp_bf16=args.amp_bf16,
            )
            print(
                f"seed={seed} mean={scores[offset].mean():.2f} max={scores[offset].max()}",
                flush=True,
            )
    np.save(args.output_dir / "terminal_scores.npy", scores)
    rows = summary_rows(
        scores,
        bootstrap_repetitions=args.bootstrap_repetitions,
        rng_seed=args.rng_seed,
    )
    with (args.output_dir / "best_of_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            "best_of={samples:3d} mean={mean:.2f} p10={p10:.0f} "
            "p50={p50:.0f} p90={p90:.0f} p99={p99:.0f}".format(**row)
        )


if __name__ == "__main__":
    main()
