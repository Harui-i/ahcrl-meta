"""C-League A 用 PPO-EWMA (Modula optimizer) trainer。"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from ahcrl.contests.ahc063.train_ppo import ProximalPolicyEWMA
from ahcrl.envs import RustVecEnv, cargo_server_command
from ahcrl.training import (
    ENTROPY_CONFIG_DEFAULTS,
    ENTROPY_FLOAT_OPTIONAL_KEYS,
    ENTROPY_RESUME_OVERRIDE_KEYS,
    FP32MasterWeights,
    HybridModularOptimizer,
    NormalizedEntropyAccumulator,
    RolloutBuffer,
    RolloutFieldSpec,
    RunningRewardScaler,
    TrainingProgress,
    TrainingSeedCursor,
    WandbConfig,
    build_entropy_controller,
    build_optimizer,
    build_standard_ppo_metrics,
    config_for_save,
    entropy_metrics,
    finish_wandb,
    get_wandb_run_id,
    init_wandb,
    load_latest_training_checkpoint,
    optimizer_metrics,
    prepare_run_dir,
    resolve_config,
    save_training_checkpoint,
    update_run_state,
    write_config,
)
from ahcrl.training.ppo import policy_surrogate

from .encoder import ACTION_COUNT
from .model import PPOModel
from .train_supervised import load_policy_checkpoint

ROOT = Path(__file__).resolve().parents[4]
RL_TOOLS_MANIFEST = ROOT / "contests" / "c-league2026-2-open" / "rl-tools" / "Cargo.toml"

DEFAULT_CONFIG: dict[str, Any] = {
    "num_envs": 4,
    "env_workers": 0,
    "total_steps": 4096,
    "rollout_steps": 32,
    "seed_start": 0,
    "seed_stride": 1,
    "device": "cpu",
    "compile": False,
    "amp_bf16": True,
    "lr": 0.0010254984,
    "optimizer": "modula",
    "weight_decay": 0.0,
    "modula_momentum": 0.95,
    "modula_nesterov": False,
    "modula_diagnostics_interval": 10,
    "modula_initialize": True,
    "modula_project": False,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "epochs": 1,
    "minibatch_size": 32,
    "entropy_coef": 0.01,
    **ENTROPY_CONFIG_DEFAULTS,
    "value_coef": 0.5,
    "max_grad_norm": 0.5,
    "proximal_ewma": True,
    "proximal_ewma_com": 256.0,
    "reward_scale": True,
    "artifact_dir": ROOT / "contests/c-league2026-2-open/artifacts/ppo",
    "checkpoint_interval_updates": 1,
    "model_channels": 32,
    "model_blocks": 2,
    "wandb_enabled": False,
    "wandb_project": "ahcrl-meta-c_league2026_2_open",
    "wandb_entity": None,
    "wandb_name": None,
    "wandb_mode": "online",
    "wandb_tags": [],
}
RUNTIME_KEYS = {"run_dir", "resume_dir", "init_checkpoint"}
WANDB_KEYS = {
    "wandb_enabled",
    "wandb_project",
    "wandb_entity",
    "wandb_name",
    "wandb_mode",
    "wandb_tags",
}


def create_model(args: argparse.Namespace, device: torch.device) -> PPOModel:
    return PPOModel(args.model_channels, args.model_blocks).to(device)


def _tensor(array: np.ndarray, device: torch.device, *, mask: bool = False) -> torch.Tensor:
    result = torch.from_numpy(array.copy()).to(device=device)
    if mask:
        return result.bool()
    return result.float()


def _bf16_autocast(args: argparse.Namespace, device: torch.device) -> torch.autocast:
    """Return CUDA bf16 autocast, while keeping CPU smoke runs in FP32."""
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=args.amp_bf16 and device.type == "cuda",
    )


def _model_observations(
    obs: dict[str, np.ndarray], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        _tensor(obs["target"], device) / 1.0,
        _tensor(obs["occupied"], device) / 1.0,
        _tensor(obs["action_mask"], device, mask=True),
    )


def _make_buffer(args: argparse.Namespace, obs: dict[str, np.ndarray]) -> RolloutBuffer:
    return RolloutBuffer(
        args.rollout_steps,
        args.num_envs,
        {
            "target": RolloutFieldSpec((30, 30), torch.float32, torch.device("cpu")),
            "occupied": RolloutFieldSpec((30, 30), torch.float32, torch.device("cpu")),
            "actions": RolloutFieldSpec((), torch.int64, torch.device("cpu")),
            "logprobs": RolloutFieldSpec((), torch.float32, torch.device("cpu")),
            "rewards": RolloutFieldSpec((), torch.float32, torch.device("cpu")),
            "dones": RolloutFieldSpec((), torch.float32, torch.device("cpu")),
            "scores": RolloutFieldSpec((), torch.int64, torch.device("cpu")),
            "masks": RolloutFieldSpec((ACTION_COUNT,), torch.bool, torch.device("cpu")),
        },
    )


def collect_rollout(
    model: nn.Module,
    env: RustVecEnv,
    obs: dict[str, np.ndarray],
    args: argparse.Namespace,
    device: torch.device,
    scaler: RunningRewardScaler | None,
    seed_cursor: TrainingSeedCursor,
    buffer: RolloutBuffer,
) -> tuple[dict[str, torch.Tensor], dict[str, np.ndarray]]:
    buffer.reset()
    for step in range(args.rollout_steps):
        target, occupied, mask = _model_observations(obs, device)
        with torch.inference_mode(), _bf16_autocast(args, device):
            logits = model.policy_logits(target, occupied)  # type: ignore[attr-defined]
            dist = Categorical(logits=logits.float().masked_fill(~mask, -1e9))
            action = dist.sample()
            logprob = dist.log_prob(action)
        result = env.step(action.cpu().numpy())
        buffer.store(
            step,
            target=target.cpu(),
            occupied=occupied.cpu(),
            actions=action.cpu(),
            logprobs=logprob.float().cpu(),
            rewards=torch.from_numpy(result.reward.copy()),
            dones=torch.from_numpy(result.done.astype(np.float32)),
            scores=torch.from_numpy(result.score.copy()),
            masks=mask.cpu(),
        )
        obs = result.obs
        if result.done.any():
            obs = env.reset_done(
                result.done, seed_cursor.allocate_block(args.num_envs), seed_cursor.seed_stride
            )

    stored = buffer.as_dict()
    with torch.inference_mode(), _bf16_autocast(args, device):
        next_target, next_occupied, _ = _model_observations(obs, device)
        next_value = model.value_predictions(next_target, next_occupied).float().cpu()  # type: ignore[attr-defined]
        flat_target = stored["target"].flatten(0, 1)
        flat_occupied = stored["occupied"].flatten(0, 1)
        value_batch_size = max(int(args.minibatch_size), 1)
        value_chunks: list[torch.Tensor] = []
        for start in range(0, flat_target.shape[0], value_batch_size):
            value_chunks.append(
                model.value_predictions(  # type: ignore[attr-defined]
                    flat_target[start : start + value_batch_size].to(device),
                    flat_occupied[start : start + value_batch_size].to(device),
                )
                .float()
                .cpu()
            )
        values = torch.cat(value_chunks)
    stored["values"] = values.float().cpu().reshape(args.rollout_steps, args.num_envs)
    rewards = stored["rewards"]
    scaled_rewards = scaler.scale(rewards) if scaler is not None else rewards
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(args.num_envs)
    for index in reversed(range(args.rollout_steps)):
        next_value_step = (
            next_value if index == args.rollout_steps - 1 else stored["values"][index + 1]
        )
        nonterminal = 1.0 - stored["dones"][index]
        delta = (
            scaled_rewards[index]
            + args.gamma * next_value_step * nonterminal
            - stored["values"][index]
        )
        last_gae = delta + args.gamma * args.gae_lambda * nonterminal * last_gae
        advantages[index] = last_gae
    return (
        stored
        | {
            "scaled_rewards": scaled_rewards,
            "advantages": advantages,
            "returns": advantages + stored["values"],
        },
        obs,
    )


def update_model(
    model: nn.Module,
    raw_model: PPOModel,
    optimizer: Any,
    rollout: dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
    master: FP32MasterWeights,
    proximal: ProximalPolicyEWMA | None,
    entropy_coef: float | None = None,
) -> dict[str, float]:
    active_entropy_coef = args.entropy_coef if entropy_coef is None else entropy_coef
    target = rollout["target"].flatten(0, 1).to(device)
    occupied = rollout["occupied"].flatten(0, 1).to(device)
    actions = rollout["actions"].flatten().to(device)
    old_logprob = rollout["logprobs"].flatten().to(device)
    advantages = rollout["advantages"].flatten().to(device)
    returns = rollout["returns"].flatten().to(device)
    masks = rollout["masks"].flatten(0, 1).to(device)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    total = {
        key: 0.0
        for key in (
            "policy_loss",
            "value_loss",
            "entropy",
            "clip_frac",
            "weighted_policy_loss",
            "weighted_value_loss",
            "entropy_loss",
            "total_loss",
        )
    }
    norm_entropy_acc = NormalizedEntropyAccumulator()
    count = 0
    for _ in range(args.epochs):
        permutation = torch.randperm(target.shape[0], device=device)
        for start in range(0, target.shape[0], args.minibatch_size):
            index = permutation[start : start + args.minibatch_size]
            with _bf16_autocast(args, device):
                logits, value = model(target[index], occupied[index])
                proximal_logits = None
                if proximal is not None:
                    with torch.inference_mode():
                        proximal_logits = proximal.model(target[index], occupied[index])
            dist = Categorical(logits=logits.float().masked_fill(~masks[index], -1e9))
            new_logprob = dist.log_prob(actions[index])
            proximal_logprob = None
            if proximal_logits is not None:
                proximal_dist = Categorical(
                    logits=proximal_logits.float().masked_fill(~masks[index], -1e9)
                )
                proximal_logprob = proximal_dist.log_prob(actions[index])
            result = policy_surrogate(
                new_logprob=new_logprob,
                behavior_logprob=old_logprob[index],
                advantages=advantages[index],
                clip=args.clip,
                proximal_logprob=proximal_logprob,
                max_abs_log_ratio=20.0 if isinstance(optimizer, HybridModularOptimizer) else None,
                target_kl=0.03 if isinstance(optimizer, HybridModularOptimizer) else None,
            )
            if (
                result.stop_reason is not None
                or result.loss is None
                or result.clipping_ratio is None
            ):
                continue
            policy_loss = result.loss
            value_loss = 0.5 * (value.float() - returns[index]).square().mean()
            raw_entropy = dist.entropy()
            entropy = raw_entropy.mean()
            norm_entropy = norm_entropy_acc.add(raw_entropy, masks[index])
            use_normalized_entropy = (
                args.normalized_entropy or args.entropy_target_start is not None
            )
            entropy_term = norm_entropy if use_normalized_entropy else entropy
            loss = policy_loss + args.value_coef * value_loss - active_entropy_coef * entropy_term
            raw_model.zero_grad(set_to_none=True)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            master.copy_gradients_from_model()
            grad_norm = (
                optimizer.validate_gradients()
                if isinstance(optimizer, HybridModularOptimizer)
                else float(nn.utils.clip_grad_norm_(master.parameters, args.max_grad_norm))
            )
            optimizer.step()
            master.copy_master_to_model()
            if proximal is not None:
                proximal.update(master.parameters)
            total["policy_loss"] += float(policy_loss.item())
            total["value_loss"] += float(value_loss.item())
            total["entropy"] += float(entropy.item())
            total["clip_frac"] += float(
                (result.clipping_ratio.sub(1.0).abs() > args.clip).float().mean().item()
            )
            total["weighted_policy_loss"] += float(policy_loss.item())
            total["weighted_value_loss"] += float(args.value_coef * value_loss.item())
            total["entropy_loss"] += float(-active_entropy_coef * entropy_term.item())
            total["total_loss"] += float(loss.item())
            total["grad_norm"] = grad_norm
            total["current_behavior_approx_kl"] = (
                float(result.current_behavior_approx_kl.item())
                if result.current_behavior_approx_kl is not None
                else 0.0
            )
            count += 1
    return (
        {
            key: value / max(count, 1)
            if key not in {"grad_norm", "current_behavior_approx_kl"}
            else value
            for key, value in total.items()
        }
        | norm_entropy_acc.stats()
        | optimizer_metrics(optimizer)
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--resume-dir", type=Path, default=argparse.SUPPRESS)
    parser.add_argument("--init-checkpoint", type=Path, default=argparse.SUPPRESS)
    for key, default in DEFAULT_CONFIG.items():
        if key in WANDB_KEYS:
            continue
        option = "--" + key.replace("_", "-")
        if isinstance(default, bool):
            parser.add_argument(option, dest=key, action="store_true", default=argparse.SUPPRESS)
            parser.add_argument(
                "--no-" + key.replace("_", "-"),
                dest=key,
                action="store_false",
                default=argparse.SUPPRESS,
            )
        elif isinstance(default, Path):
            parser.add_argument(option, dest=key, type=Path, default=argparse.SUPPRESS)
        elif default is None:
            arg_type = float if key in ENTROPY_FLOAT_OPTIONAL_KEYS else str
            parser.add_argument(option, dest=key, type=arg_type, default=argparse.SUPPRESS)
        else:
            parser.add_argument(option, dest=key, type=type(default), default=argparse.SUPPRESS)
    parser.add_argument(
        "--wandb", dest="wandb_enabled", action="store_true", default=argparse.SUPPRESS
    )
    parser.add_argument(
        "--no-wandb",
        "--no-wandb-enabled",
        dest="wandb_enabled",
        action="store_false",
        default=argparse.SUPPRESS,
    )
    parser.add_argument("--wandb-project", default=argparse.SUPPRESS)
    parser.add_argument("--wandb-entity", default=argparse.SUPPRESS)
    parser.add_argument("--wandb-name", default=argparse.SUPPRESS)
    parser.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--wandb-tag",
        dest="wandb_tags",
        action="append",
        default=argparse.SUPPRESS,
    )
    cli = vars(parser.parse_args(argv))
    config_path = cli.pop("config", None)
    resume_dir = cli.pop("resume_dir", None)
    init_checkpoint = cli.pop("init_checkpoint", None)
    if resume_dir is not None and init_checkpoint is not None:
        raise ValueError("resume_dir and init_checkpoint are mutually exclusive")
    config = resolve_config(
        DEFAULT_CONFIG,
        cli_values=cli,
        config_path=config_path,
        resume_dir=resume_dir,
        allowed_resume_override_keys={
            "total_steps",
            "num_envs",
            "env_workers",
            "lr",
            "epochs",
            *ENTROPY_RESUME_OVERRIDE_KEYS,
            "wandb_enabled",
            "wandb_project",
            "wandb_entity",
            "wandb_name",
            "wandb_mode",
            "wandb_tags",
        },
        path_keys=("artifact_dir",),
    )
    config["resume_dir"] = resume_dir
    config["init_checkpoint"] = init_checkpoint
    if config["checkpoint_interval_updates"] <= 0:
        raise ValueError("checkpoint_interval_updates must be positive")
    if config["minibatch_size"] <= 0:
        raise ValueError("minibatch_size must be positive")
    build_entropy_controller(config)
    return argparse.Namespace(**config)


def main() -> None:
    args = parse_args()
    args.run_dir = prepare_run_dir(artifact_dir=args.artifact_dir, resume_dir=args.resume_dir)
    device = torch.device(args.device)
    seed_cursor = TrainingSeedCursor(args.seed_start, args.seed_stride)
    torch.manual_seed(args.seed_start)
    np.random.seed(args.seed_start % (1 << 32))
    raw_model = create_model(args, device)
    learnable_parameters = sum(
        parameter.numel() for parameter in raw_model.parameters() if parameter.requires_grad
    )
    print(f"learnable parameters: {learnable_parameters:,}", flush=True)
    if args.init_checkpoint is not None:
        load_policy_checkpoint(
            args.init_checkpoint,
            policy=raw_model.policy,
            device=device,
            model_channels=args.model_channels,
            model_blocks=args.model_blocks,
        )
    master = FP32MasterWeights(raw_model)
    optimizer = build_optimizer(model=raw_model, master_weights=master, config=vars(args))
    if (
        isinstance(optimizer, HybridModularOptimizer)
        and args.modula_initialize
        and args.resume_dir is None
        and args.init_checkpoint is None
    ):
        optimizer.initialize_modular_parameters()
        master.copy_master_to_model()
    proximal = (
        ProximalPolicyEWMA(cast(Any, raw_model), master.parameters, args.proximal_ewma_com)
        if args.proximal_ewma
        else None
    )
    scaler = RunningRewardScaler() if args.reward_scale else None
    entropy_controller = build_entropy_controller(vars(args))
    global_step = update = 0
    if args.resume_dir is not None:
        checkpoint = load_latest_training_checkpoint(
            args.resume_dir, model=raw_model, optimizer=optimizer, device=device
        )
        global_step, update = checkpoint.progress.global_step, checkpoint.progress.update
        seed_cursor = TrainingSeedCursor.from_checkpoint(
            checkpoint, seed_start=args.seed_start, seed_stride=args.seed_stride
        )
        master.load_state_dict(checkpoint.extras["master_weights"])
        master.copy_master_to_model()
        if (
            entropy_controller is not None
            and checkpoint.extras.get("entropy_controller") is not None
        ):
            entropy_controller.load_state_dict(checkpoint.extras["entropy_controller"])
    env = RustVecEnv(
        cargo_server_command(RL_TOOLS_MANIFEST),
        args.num_envs,
        workers=args.env_workers,
        seed_start=seed_cursor.allocate_block(args.num_envs),
        seed_stride=args.seed_stride,
        cwd=ROOT,
    )
    model: nn.Module = cast(nn.Module, torch.compile(raw_model) if args.compile else raw_model)
    obs = env.obs
    buffer = _make_buffer(args, obs)
    saved_config = config_for_save(vars(args), runtime_keys=RUNTIME_KEYS)
    wandb_run = None
    started = time.time()
    try:
        wandb_run = init_wandb(
            WandbConfig(
                enabled=args.wandb_enabled,
                project=args.wandb_project,
                entity=args.wandb_entity,
                name=args.wandb_name,
                mode=args.wandb_mode,
                tags=args.wandb_tags,
            ),
            resolved_config=saved_config,
            run_id=get_wandb_run_id(args.run_dir),
        )
        write_config(args.run_dir, saved_config)
        while global_step < args.total_steps:
            rollout, obs = collect_rollout(
                model, env, obs, args, device, scaler, seed_cursor, buffer
            )
            current_entropy_coef = (
                entropy_controller.coef if entropy_controller is not None else args.entropy_coef
            )
            stats = update_model(
                model,
                raw_model,
                optimizer,
                rollout,
                args,
                device,
                master,
                proximal,
                entropy_coef=current_entropy_coef,
            )
            entropy_update = (
                entropy_controller.update(
                    stats["normalized_entropy"],
                    progress=global_step / max(args.total_steps, 1),
                )
                if entropy_controller is not None and stats["normalized_entropy_valid_count"] > 0.0
                else None
            )
            global_step += args.num_envs * args.rollout_steps
            update += 1
            checkpoint = None
            if update % args.checkpoint_interval_updates == 0 or global_step >= args.total_steps:
                checkpoint = save_training_checkpoint(
                    args.run_dir,
                    model=raw_model,
                    optimizer=optimizer,
                    config=saved_config,
                    progress=TrainingProgress(global_step=global_step, update=update),
                    extras={
                        "seed_cursor": seed_cursor.state_dict(),
                        "master_weights": master.state_dict(),
                        "proximal_policy_ewma": (
                            None if proximal is None else proximal.state_dict()
                        ),
                        "reward_scaler": None if scaler is None else scaler.state_dict(),
                        "entropy_controller": (
                            None if entropy_controller is None else entropy_controller.state_dict()
                        ),
                    },
                )
            metrics = build_standard_ppo_metrics(
                update=update,
                global_step=global_step,
                elapsed=max(time.time() - started, 1e-6),
                rollout=rollout,
                update_stats=stats,
            )
            metrics["train/next_seed_start"] = seed_cursor.next_seed_start
            metrics |= entropy_metrics(
                stats, entropy_coef=current_entropy_coef, entropy_update=entropy_update
            )
            update_run_state(
                args.run_dir,
                global_step=global_step,
                update=update,
                wandb_run_id=None if wandb_run is None else wandb_run.id,
            )
            print(
                f"update={update} step={global_step} fps={metrics['summary/fps']:.1f} "
                f"mean_reward={metrics['train/mean_reward']:.5f} "
                f"entropy={stats['entropy']:.5f} norm_ent={stats['normalized_entropy']:.4f} "
                f"ent_coef={current_entropy_coef:.6f} checkpoint={checkpoint}",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log(metrics, step=global_step)
    finally:
        env.close()
        finish_wandb(wandb_run)


if __name__ == "__main__":
    main()
