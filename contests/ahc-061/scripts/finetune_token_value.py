"""Fit a PF-aligned token critic and evaluate it with fixed one-ply search."""

import argparse
import copy
import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from finetune_qat_value import collect_rollouts
from finetune_token_policy_qat import inference_model
from torch import nn

import wandb
from ahcrl.contests.ahc061.encoder import (
    CRITIC_FEATURE_SHAPE,
    PLANE_ORACLE_PARAM_START,
    PLANE_PLAYER_SCORE_START,
)
from ahcrl.contests.ahc061.model import PPOModel
from ahcrl.contests.ahc061.train_ppo import (
    EPISODE_STEPS,
    RL_TOOLS_MANIFEST,
    ROOT,
    _obs_to_planes,
    _to_model_tensor,
    create_model,
)
from ahcrl.envs import RustVecEnv, cargo_server_command


def fit_value(
    teacher: PPOModel, data: dict[str, torch.Tensor], device: torch.device, epochs: int, run
) -> nn.Module:
    value = copy.deepcopy(teacher.value).train().requires_grad_(True)
    optimizer = torch.optim.AdamW(value.parameters(), lr=3e-4, weight_decay=1e-4)
    steps_per_epoch = len(data["planes"]) // 512
    for epoch in range(epochs):
        losses = []
        for batch, indices in enumerate(torch.randperm(len(data["planes"])).split(512)):
            fraction = (epoch * steps_per_epoch + batch) / max(epochs * steps_per_epoch - 1, 1)
            optimizer.param_groups[0]["lr"] = 3e-4 * (
                0.05 + 0.475 * (1 + math.cos(math.pi * fraction))
            )
            planes = data["planes"][indices].to(device=device, dtype=torch.bfloat16)
            if teacher.observation_normalizer is not None:
                planes = teacher.observation_normalizer.normalize(planes)
            pf = data["pf_cfs"][indices].to(device=device, dtype=torch.bfloat16)
            oracle_value = data["t_values"][indices].to(device)
            mc = data["mc_returns"][indices].to(device)
            target = torch.where(
                data["is_greedy"][indices].to(device), (oracle_value + mc) * 0.5, oracle_value
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = value(planes, pf).flatten().float()
                loss = F.huber_loss(pred, target)
            loss.backward()
            nn.utils.clip_grad_norm_(value.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
        mean = torch.stack(losses).mean().item()
        print(f"value epoch={epoch + 1} loss={mean:.6f}", flush=True)
        run.log({"epoch": epoch + 1, "train/value_huber": mean})
    return value.eval().to(dtype=torch.bfloat16)


@torch.inference_mode()
def search_batch(
    env: RustVecEnv,
    actor: PPOModel,
    policy: Callable[..., torch.Tensor],
    value: Callable[..., torch.Tensor],
    device: torch.device,
    reward_std: float,
    gamma: float,
    seed: int,
) -> np.ndarray:
    obs = env.reset(seed, 1)
    for _ in range(EPISODE_STEPS):
        planes = _obs_to_planes(obs, device)
        if actor.observation_normalizer is not None:
            planes = actor.observation_normalizer.normalize(planes)
        af = _to_model_tensor(obs["action_features"], device)
        mask = torch.from_numpy(obs["mask"]).to(device=device, dtype=torch.bool)
        logits = policy(planes, af).float().masked_fill(~mask, -torch.inf)
        top_logits, top_actions = logits.topk(5, dim=-1)
        candidates = top_actions.cpu().numpy()
        valid = top_logits.isfinite().cpu().numpy()
        rows, columns = np.nonzero(valid)
        roots = env.begin_search()
        try:
            _, children = env.search_expand(roots[rows], candidates[rows, columns])
        finally:
            env.end_search()
        estimate = torch.from_numpy(children.reward.copy()).to(device) / reward_std
        live = np.flatnonzero(~children.done)
        if len(live):
            child_obs = {
                name: field[live]
                for name, field in children.obs.items()
                if name in ("spatial_planes", "scalars")
            }
            child_planes = _obs_to_planes(child_obs, device)
            if actor.observation_normalizer is not None:
                child_planes = actor.observation_normalizer.normalize(child_planes)
            # The compact observation places the PF parameter planes after
            # five global scalars and the eight player scores.
            start = 5 + PLANE_ORACLE_PARAM_START - PLANE_PLAYER_SCORE_START
            pf = _to_model_tensor(
                child_obs["scalars"][:, start : start + math.prod(CRITIC_FEATURE_SHAPE)],
                device,
            ).reshape(-1, *CRITIC_FEATURE_SHAPE)
            estimate[live] += gamma * value(child_planes, pf).flatten().float()
        scores = top_logits * 0.15
        scores[rows, columns] += estimate
        actions = top_actions.gather(1, scores.argmax(1, keepdim=True)).flatten().cpu().numpy()
        result = env.step(actions)
        obs = result.obs
    return result.score.copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-seeds", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.eval_seeds <= 0 or args.epochs <= 0:
        parser.error("evaluation seeds and epochs must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(10000)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    scale = checkpoint["extras"]["reward_scaler"]
    reward_std = max(math.sqrt(scale["m2"] / scale["count"]), scale["epsilon"])
    gamma = float(cfg["gamma"])
    teacher = create_model(argparse.Namespace(**cfg), torch.device("cpu")).to(device)
    teacher.load_state_dict(checkpoint["model"])
    teacher.eval().requires_grad_(False)
    with wandb.init(
        project="ahcrl-meta-ahc061",
        name="ahc061-rope-g100-pf-value-blend",
        config={
            "checkpoint": str(args.checkpoint),
            "seed": 10000,
            "epochs": args.epochs,
            "training_episodes": 2048,
            "training_seed_start": 5_000_000,
            "evaluation_seed_start": 6_000_000,
            "eval_seeds": args.eval_seeds,
            "pf_particles": 64,
            "top_k": 5,
            "policy_weight": 0.15,
        },
    ) as run:
        data = collect_rollouts(
            teacher,
            num_episodes=2048,
            seed_start=5_000_000,
            pf_particles=64,
            gamma=gamma,
            reward_std=reward_std,
            device=device,
            noisy_fraction=0.2,
            noisy_temp=0.5,
        )
        value = fit_value(teacher, data, device, args.epochs, run)
        del data
        model = inference_model(teacher, teacher.policy)
        value_checkpoint = dict(checkpoint["model"])
        value_checkpoint.update(
            {f"value.{name}": t.detach().cpu() for name, t in value.state_dict().items()}
        )
        torch.save(
            {
                **checkpoint,
                "model": value_checkpoint,
                "optimizer": {},
                "extras": {"reward_scaler": scale},
            },
            args.output / "value_blend_bf16.pt",
        )
        policy = torch.compile(model.policy)
        critics = {"original": torch.compile(model.value), "blend": torch.compile(value)}
        scores: dict[str, list[int]] = {label: [] for label in critics}
        start = 6_000_000
        for seed in range(start, start + args.eval_seeds, 256):
            count = min(256, start + args.eval_seeds - seed)
            with RustVecEnv(
                cargo_server_command(RL_TOOLS_MANIFEST),
                count,
                config={"pf_particles": 64, "seed_group_size": 1, "compact_obs": True},
                workers=12,
                seed_start=seed,
                seed_stride=1,
                cwd=ROOT,
            ) as env:
                for label, critic in critics.items():
                    batch_scores = search_batch(
                        env, model, policy, critic, device, reward_std, gamma, seed
                    )
                    scores[label].extend(batch_scores.tolist())
            print(
                f"evaluated={len(scores['original'])}/{args.eval_seeds} "
                f"original={np.mean(scores['original']):.2f} blend={np.mean(scores['blend']):.2f}",
                flush=True,
            )
            (args.output / "partial_scores.json").write_text(json.dumps(scores))
        delta = np.array(scores["blend"]) - np.array(scores["original"])
        rng = np.random.default_rng(0)
        sample = np.concatenate([rng.choice(delta, (1000, len(delta))).mean(1) for _ in range(20)])
        result = {
            "wandb_url": run.url,
            "episode_seeds": [start, start + args.eval_seeds - 1],
            "mean": {label: float(np.mean(values)) for label, values in scores.items()},
            "difference": float(delta.mean()),
            "ci95": np.quantile(sample, [0.025, 0.975]).tolist(),
            "seed_scores": scores,
        }
        run.summary["held_out/original"] = result["mean"]["original"]
        run.summary["held_out/blend"] = result["mean"]["blend"]
        run.summary["held_out/blend_minus_original"] = result["difference"]
        (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
        print(
            json.dumps({key: value for key, value in result.items() if key != "seed_scores"}),
            flush=True,
        )


if __name__ == "__main__":
    main()
