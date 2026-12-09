"""Held-out evaluation for AHC061 PPO checkpoints using RustVecEnv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from ahcrl.contests.ahc061.train_ppo import (
    EPISODE_STEPS,
    MODEL_DTYPE,
    RL_TOOLS_MANIFEST,
    ROOT,
    create_model,
)
from ahcrl.envs import RustVecEnv, cargo_server_command


def evaluate_checkpoint(
    checkpoint_path: Path,
    *,
    seed_start: int = 0,
    num_seeds: int = 100,
    temperature: float = 0.0,
    device_name: str = "cuda",
    pf_particles: int | None = None,
    rng_seed: int = 42,
) -> dict[str, float | int | str]:
    device = torch.device(
        device_name if device_name != "cuda" or torch.cuda.is_available() else "cpu"
    )
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = payload["config"]
    args = argparse.Namespace(
        model_channels=int(config["model_channels"]),
        model_critic_channels=int(config.get("model_critic_channels", 0)),
        model_blocks=int(config["model_blocks"]),
        model_kernel_size=int(config.get("model_kernel_size", 3)),
        model_global_context=bool(config.get("model_global_context", False)),
        model_grid_attention=bool(config.get("model_grid_attention", False)),
        model_token_heads=int(config.get("model_token_heads", 0)),
        obs_norm=bool(config.get("obs_norm", True)),
        obs_norm_epsilon=float(config.get("obs_norm_epsilon", 1e-8)),
    )
    model = create_model(args, device)
    model.load_state_dict(payload["model"])
    model.eval()
    active_pf = int(config.get("pf_particles", 16)) if pf_particles is None else pf_particles

    torch.manual_seed(rng_seed)
    scores = np.zeros(num_seeds, dtype=np.int64)
    with RustVecEnv(
        cargo_server_command(RL_TOOLS_MANIFEST),
        num_seeds,
        config={
            "fixed_m": config.get("fixed_m"),
            "fixed_u": config.get("fixed_u"),
            "pf_particles": active_pf,
            "seed_group_size": 1,
        },
        workers=0,
        seed_start=seed_start,
        seed_stride=1,
        cwd=ROOT,
    ) as env:
        obs = env.obs
        for _ in range(EPISODE_STEPS):
            planes = torch.from_numpy(obs["planes"]).to(
                device=device, dtype=MODEL_DTYPE if device.type == "cuda" else torch.float32
            )
            action_features = torch.from_numpy(obs["action_features"]).to(
                device=device, dtype=MODEL_DTYPE if device.type == "cuda" else torch.float32
            )
            mask = torch.from_numpy(obs["mask"]).to(device=device)
            with torch.inference_mode():
                logits = model.policy_logits(
                    planes, normalize_input=True, action_features=action_features
                ).float()
                masked_logits = logits.masked_fill(~mask, -1e9)
                if temperature <= 0.0:
                    actions = masked_logits.argmax(dim=-1)
                else:
                    actions = Categorical(logits=masked_logits / temperature).sample()
            result = env.step(actions.cpu().numpy())
            obs = result.obs
            scores = result.score.copy()

    return {
        "checkpoint": str(checkpoint_path),
        "seed_start": seed_start,
        "num_seeds": num_seeds,
        "temperature": temperature,
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std()),
        "score_min": int(scores.min()),
        "score_max": int(scores.max()),
        "total_score": int(scores.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--num-seeds", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pf-particles", type=int, default=None)
    parser.add_argument("--rng-seed", type=int, default=42)
    args = parser.parse_args()
    result = evaluate_checkpoint(
        args.checkpoint,
        seed_start=args.seed_start,
        num_seeds=args.num_seeds,
        temperature=args.temperature,
        device_name=args.device,
        pf_particles=args.pf_particles,
        rng_seed=args.rng_seed,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
