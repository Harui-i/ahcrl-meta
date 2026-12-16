"""Policy-only fake-Q4/Q8 fine-tuning of the AHC061 token model."""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from finetune_qat_value import collect_rollouts, fake_quantize_tensor
from torch.func import functional_call

import wandb
from ahcrl.contests.ahc061.encoder import reconstruct_planes, split_planes
from ahcrl.contests.ahc061.model import PPOModel
from ahcrl.contests.ahc061.train_ppo import (
    RL_TOOLS_MANIFEST,
    ROOT,
    create_model,
    run_fixed_seed_evaluation,
)
from ahcrl.envs import RustVecEnv, cargo_server_command


def quantized_parameters(policy: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: fake_quantize_tensor(
            param,
            is_q8=name.endswith((".attention.qkv.weight", ".attention.output.weight")),
        )
        for name, param in policy.named_parameters()
    }


@torch.no_grad()
def inference_model(teacher: PPOModel, policy: torch.nn.Module | None = None) -> PPOModel:
    model = copy.deepcopy(teacher).eval()
    if policy is not None:
        for name, weight in quantized_parameters(policy).items():
            model.policy.get_parameter(name).copy_(weight)
    model.policy.to(dtype=torch.bfloat16)
    model.value.to(dtype=torch.bfloat16)
    return model


def policy_metrics(
    policy: torch.nn.Module,
    teacher: PPOModel,
    data: dict[str, torch.Tensor],
    indices: torch.Tensor,
    *,
    quantize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = next(policy.parameters()).device
    x = reconstruct_planes(
        data["spatial"][indices].to(device=device, dtype=torch.bfloat16),
        data["scalars"][indices].to(device=device, dtype=torch.bfloat16),
    )
    if teacher.observation_normalizer is not None:
        x = teacher.observation_normalizer.normalize(x)
    af = data["afs"][indices].to(device=device, dtype=torch.bfloat16)
    mask = data["masks"][indices].to(device)
    target = data["t_logits"][indices].to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = (
            functional_call(policy, quantized_parameters(policy), (x, af))
            if quantize
            else policy(x, af)
        ).float()
    target = target.masked_fill(~mask, -1e9)
    masked = pred.masked_fill(~mask, -1e9)
    teacher_prob = (target / 1.5).softmax(dim=-1)
    kl = F.kl_div((masked / 1.5).log_softmax(dim=-1), teacher_prob, reduction="batchmean")
    delta = (pred - data["t_logits"][indices].to(device)).masked_fill(~mask, 0.0)
    count = mask.sum(dim=-1, keepdim=True).clamp_min(1)
    centered = (delta - delta.sum(dim=-1, keepdim=True) / count).masked_fill(~mask, 0.0)
    mse = centered.square().sum() / count.sum()
    agree = (target.argmax(dim=-1) == masked.argmax(dim=-1)).float().mean()
    return kl + 0.05 * mse, torch.stack((kl, agree))


@torch.no_grad()
def validation(
    policy: torch.nn.Module, teacher: PPOModel, data: dict[str, torch.Tensor], *, quantize: bool
) -> dict[str, float]:
    result = []
    for indices in torch.arange(len(data["t_logits"])).split(512):
        _, stats = policy_metrics(policy, teacher, data, indices, quantize=quantize)
        result.append(stats * len(indices))
    kl, agree = (torch.stack(result).sum(dim=0) / len(data["t_logits"])).tolist()
    return {"policy_kl": kl, "top1_agreement": agree}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=12)
    parser.add_argument("--eval-seed-start", type=int, default=6_000_000)
    parser.add_argument("--eval-seeds", type=int, default=4096)
    args = parser.parse_args()
    if not 0 < args.episodes <= 12288 or args.episodes % 128:
        parser.error("use 128–12288 training episodes in multiples of 128")
    if not math.isfinite(args.epochs) or args.epochs <= 0:
        parser.error("--epochs must be finite and positive")
    steps_per_epoch = args.episodes * 100 // 512
    total_steps = round(args.epochs * steps_per_epoch)
    if total_steps == 0 or args.eval_seed_start < 0 or args.eval_seeds <= 0:
        parser.error("expected at least one training update and a valid evaluation range")
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(10000)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    if not cfg.get("model_token_heads"):
        raise ValueError("expected an AHC061 token checkpoint")
    teacher = create_model(argparse.Namespace(**cfg), torch.device("cpu")).to(device)
    teacher.load_state_dict(payload["model"])
    teacher.eval().requires_grad_(False)
    student = copy.deepcopy(teacher.policy).train().requires_grad_(True)
    optimizer = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=1e-4)
    training_shards = [(min(args.episodes, 1024), 7000)]
    for offset in range(0, args.episodes - 1024, 1024):
        count = min(1024, args.episodes - 1024 - offset)
        training_shards.append((count, 4_000_000 + offset))
    eval_end = args.eval_seed_start + args.eval_seeds
    for count, start in [*training_shards, (128, 8500)]:
        if args.eval_seed_start < start + count and start < eval_end:
            parser.error("evaluation seeds overlap training or validation")
    with wandb.init(
        project="ahcrl-meta-ahc061",
        name=f"ahc061-rope-g100-policy-qat-{args.episodes}ep",
        config={
            "checkpoint": str(args.checkpoint),
            "episodes": args.episodes,
            "epochs": args.epochs,
            "seed": 10000,
            "pf_particles": 64,
            "training_shards": training_shards,
            "validation_seed_start": 8500,
            "updates": total_steps,
            "held_out_seed_start": args.eval_seed_start,
            "held_out_seeds": args.eval_seeds,
        },
    ) as run:

        def collect(count: int, seed: int) -> dict[str, torch.Tensor]:
            data = collect_rollouts(
                teacher,
                num_episodes=count,
                seed_start=seed,
                pf_particles=64,
                gamma=float(cfg["gamma"]),
                reward_std=1.0,
                device=device,
                noisy_fraction=0.2,
                noisy_temp=0.5,
            )
            spatial, scalars, _ = split_planes(data.pop("planes"))
            return {
                "spatial": spatial,
                "scalars": scalars,
                **{key: data[key] for key in ("afs", "masks", "t_logits")},
            }

        shards = [collect(count, seed) for count, seed in training_shards]
        train = (
            {key: torch.cat([shard[key] for shard in shards]) for key in shards[0]}
            if len(shards) > 1
            else shards[0]
        )
        del shards
        valid = collect(128, 8500)
        validation_results = {
            "bf16": validation(teacher.policy, teacher, valid, quantize=False),
            "ptq": validation(teacher.policy, teacher, valid, quantize=True),
        }
        for label, stats in validation_results.items():
            run.log({f"validation/{label}/{key}": value for key, value in stats.items()})
        for epoch_start in range(0, total_steps, steps_per_epoch):
            losses = []
            remaining = min(steps_per_epoch, total_steps - epoch_start)
            indices_by_batch = torch.randperm(len(train["t_logits"]))[: remaining * 512].split(512)
            for batch, indices in enumerate(indices_by_batch):
                progress = (epoch_start + batch) / max(total_steps - 1, 1)
                optimizer.param_groups[0]["lr"] = 3e-4 * (
                    0.05 + 0.475 * (1 + math.cos(math.pi * progress))
                )
                optimizer.zero_grad(set_to_none=True)
                loss, _ = policy_metrics(student, teacher, train, indices, quantize=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.detach())
            stats = validation(student, teacher, valid, quantize=True)
            completed_epochs = (epoch_start + remaining) / steps_per_epoch
            run.log(
                {
                    "epoch": completed_epochs,
                    "train/policy_loss": torch.stack(losses).mean().item(),
                    **{f"validation/qat/{key}": value for key, value in stats.items()},
                }
            )
            print(f"epoch={completed_epochs} {stats}", flush=True)
        validation_results["qat"] = stats
        del train, valid
        models = {
            label: inference_model(teacher, policy)
            for label, policy in (("bf16", None), ("ptq", teacher.policy), ("qat", student))
        }
        score_buffers: dict[str, list[int]] = {label: [] for label in models}
        for seed in range(args.eval_seed_start, eval_end, 256):
            count = min(256, eval_end - seed)
            eval_args = argparse.Namespace(
                eval_seed_start=seed, eval_seed_num=count, eval_seed_stride=1, eval_temperature=0.0
            )
            with RustVecEnv(
                cargo_server_command(RL_TOOLS_MANIFEST),
                count,
                config={"pf_particles": 64, "seed_group_size": 1, "compact_obs": True},
                workers=0,
                seed_start=seed,
                seed_stride=1,
                cwd=ROOT,
            ) as env:
                for label, model in models.items():
                    result = run_fixed_seed_evaluation(model, model, env, eval_args, device)
                    score_buffers[label].extend(score for _, score in result.seed_scores)
        scores = {label: np.array(values) for label, values in score_buffers.items()}
        for label, values in scores.items():
            run.summary[f"held_out/{label}/greedy_mean"] = float(values.mean())
        extras = payload.get("extras")
        preserved_extras = (
            {"reward_scaler": extras["reward_scaler"]}
            if isinstance(extras, dict) and "reward_scaler" in extras
            else {}
        )
        torch.save(
            {
                **payload,
                "model": {
                    name: tensor.detach().cpu()
                    for name, tensor in models["qat"].state_dict().items()
                },
                "optimizer": {},
                "extras": preserved_extras,
            },
            args.output / "policy_qat_dequantized_bf16.pt",
        )
        rng = np.random.default_rng(0)
        paired = {}
        for a, b in (("bf16", "ptq"), ("ptq", "qat"), ("bf16", "qat")):
            delta = scores[b] - scores[a]
            interval = np.quantile(
                np.concatenate(
                    [rng.choice(delta, (1000, len(delta))).mean(axis=1) for _ in range(20)]
                ),
                [0.025, 0.975],
            )
            paired[f"{b}_minus_{a}"] = {"mean": float(delta.mean()), "ci95": interval.tolist()}
        result = {
            "wandb_url": run.url,
            "episode_seeds": [args.eval_seed_start, eval_end - 1],
            "updates": total_steps,
            "mean": {key: float(value.mean()) for key, value in scores.items()},
            "validation": validation_results,
            "paired": paired,
            "seed_scores": {key: value.tolist() for key, value in scores.items()},
        }
        (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "seed_scores"}), flush=True)


if __name__ == "__main__":
    main()
