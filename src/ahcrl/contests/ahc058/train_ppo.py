"""AHC058 PPO-EWMA trainer with shared checkpointing, W&B, and Modula support."""

from __future__ import annotations

import argparse
import contextlib
import math
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from ahcrl.contests.ahc058.encoder import ACTION_COUNT, EPISODE_STEPS, NUM_FEATURES
from ahcrl.contests.ahc058.model import PPOModel
from ahcrl.envs import RustVecEnv, cargo_server_command
from ahcrl.training import (
    ENTROPY_CONFIG_DEFAULTS,
    ENTROPY_FLOAT_OPTIONAL_KEYS,
    ENTROPY_RESUME_OVERRIDE_KEYS,
    FP32MasterWeights,
    HybridModularOptimizer,
    NormalizedEntropyAccumulator,
    PolicyEWMA,
    RolloutBuffer,
    RolloutFieldSpec,
    RunningRewardScaler,
    TrainingProgress,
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

ROOT = Path(__file__).resolve().parents[4]
RL_TOOLS_MANIFEST = ROOT / "contests/ahc-058/rl-tools/Cargo.toml"
DEFAULT_CONFIG: dict[str, Any] = {
    "num_envs": 512,
    "env_workers": 0,
    "total_steps": 250_000_000,
    "rollout_steps": 500,
    "seed_start": 10_000,
    "seed_stride": 1,
    "seed_group_size": 4,
    "grpo_weight": 0.35,
    "device": "auto",
    "compile": True,
    "lr": 0.0004,
    "lr_warmup": True,
    "lr_warmup_fraction": 0.04,
    "lr_min_ratio": 0.04,
    "optimizer": "modula",
    "weight_decay": 0.0,
    "modula_target_kl": 0.03,
    "modula_momentum": 0.95,
    "modula_nesterov": True,
    "modula_diagnostics_interval": 100,
    "modula_initialize": True,
    "modula_project": False,
    # With log-apple delta rewards, gamma=1 makes the undiscounted return
    # exactly equal to log2(final apples) - log2(initial apples).
    "gamma": 1.0,
    "gae_lambda": 1.0,
    "clip": 0.2,
    "epochs": 2,
    "minibatch_size": 2048,
    "entropy_coef": 0.003,
    "entropy_coef_end": 0.00015,
    **ENTROPY_CONFIG_DEFAULTS,
    "value_coef": 5.0,
    "max_grad_norm": 0.5,
    "proximal_ewma": True,
    "proximal_ewma_com": 512.0,
    # Per-step normalization changes the weighting of gains over time.
    "reward_scale": False,
    "adv_norm_floor": 0.02,
    "artifact_dir": ROOT / "contests/ahc-058/artifacts/ppo",
    "checkpoint_interval_updates": 25,
    "model_channels": 104,
    "model_blocks": 3,
    "model_heads": 4,
    "wandb_enabled": False,
    "wandb_project": "ahcrl-meta-ahc058",
    "wandb_entity": None,
    "wandb_name": None,
    "wandb_mode": "online",
    "wandb_tags": [],
}
RUNTIME_KEYS = {"run_dir", "resume_dir"}
WANDB_KEYS = {
    "wandb_enabled",
    "wandb_project",
    "wandb_entity",
    "wandb_name",
    "wandb_mode",
    "wandb_tags",
}


def create_model(args: argparse.Namespace, device: torch.device) -> PPOModel:
    return PPOModel(args.model_channels, args.model_blocks, args.model_heads).to(device)


def _tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(array.copy()).to(device=device, dtype=torch.float32)


def _autocast(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _learning_rate(args: argparse.Namespace, global_step: int) -> float:
    """Return the linear-warmup + cosine-decay learning rate at the current step."""
    warmup_steps = args.total_steps * args.lr_warmup_fraction if args.lr_warmup else 0.0
    if args.lr_warmup and global_step < warmup_steps:
        return args.lr * min(max(global_step / warmup_steps, 0.0), 1.0)
    decay_steps = max(args.total_steps - warmup_steps, 1.0)
    progress = min(max((global_step - warmup_steps) / decay_steps, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return args.lr * (args.lr_min_ratio + (1.0 - args.lr_min_ratio) * cosine)


def _entropy_coef(args: argparse.Namespace, global_step: int) -> float:
    """Return the linearly annealed entropy coefficient at the current step."""
    progress = min(max(global_step / max(args.total_steps, 1), 0.0), 1.0)
    return args.entropy_coef + (args.entropy_coef_end - args.entropy_coef) * progress


def _compute_advantages(
    rollout: dict[str, torch.Tensor], args: argparse.Namespace, device: torch.device
) -> torch.Tensor:
    """Compute per-step normalized GAE blended with same-seed GRPO group advantages."""
    raw_advantages = rollout["advantages"].to(device)
    step_mean = raw_advantages.mean(dim=1, keepdim=True)
    step_std = raw_advantages.std(dim=1, unbiased=False, keepdim=True)
    gae_adv = ((raw_advantages - step_mean) / (step_std + args.adv_norm_floor)).flatten()
    if args.grpo_weight <= 0.0 or args.seed_group_size <= 1:
        return gae_adv
    if not rollout["dones"][-1].bool().all():
        raise ValueError("GRPO requires every environment to finish on the final rollout step")
    final_scores = rollout["scores"][-1].float().to(device) / 100_000.0
    grouped = final_scores.reshape(args.num_envs // args.seed_group_size, args.seed_group_size)
    g_mean = grouped.mean(dim=1, keepdim=True)
    g_std = grouped.std(dim=1, unbiased=False, keepdim=True)
    grpo_adv = (
        ((grouped - g_mean) / (g_std + 1e-3))
        .reshape(1, args.num_envs)
        .expand_as(raw_advantages)
        .flatten()
    )
    return (1.0 - args.grpo_weight) * gae_adv + args.grpo_weight * grpo_adv


def _set_optimizer_lr(optimizer: Any, lr: float) -> None:
    """Set LR for both shared AdamW and AHC058's Modula optimizer."""
    if isinstance(optimizer, HybridModularOptimizer):
        optimizer.lr = lr
    else:
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr


def _make_buffer(args: argparse.Namespace) -> RolloutBuffer:
    cpu = torch.device("cpu")
    return RolloutBuffer(
        args.rollout_steps,
        args.num_envs,
        {
            "features": RolloutFieldSpec((NUM_FEATURES,), torch.float32, cpu),
            "masks": RolloutFieldSpec((ACTION_COUNT,), torch.bool, cpu),
            "actions": RolloutFieldSpec((), torch.int64, cpu),
            "logprobs": RolloutFieldSpec((), torch.float32, cpu),
            "rewards": RolloutFieldSpec((), torch.float32, cpu),
            "dones": RolloutFieldSpec((), torch.float32, cpu),
            "scores": RolloutFieldSpec((), torch.int64, cpu),
        },
    )


def collect_rollout(
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    value_fn: Callable[[torch.Tensor], torch.Tensor],
    env: RustVecEnv,
    args: argparse.Namespace,
    device: torch.device,
    scaler: RunningRewardScaler | None,
    seed_cursor: int,
    buffer: RolloutBuffer,
) -> tuple[dict[str, torch.Tensor], int]:
    buffer.reset()
    obs = env.obs
    for step in range(args.rollout_steps):
        features = _tensor(obs["features"], device)
        masks = torch.from_numpy(obs["mask"].copy()).to(device=device, dtype=torch.bool)
        with torch.inference_mode(), _autocast(device):
            logits = policy_fn(features)
        with torch.inference_mode():
            dist = Categorical(logits=logits.float().masked_fill(~masks, -1e9))
            actions = dist.sample()
            logprobs = dist.log_prob(actions)
        result = env.step(actions.cpu().numpy())
        buffer.store(
            step,
            features=features.cpu(),
            masks=masks.cpu(),
            actions=actions.cpu(),
            logprobs=logprobs.cpu(),
            rewards=torch.from_numpy(result.reward.copy()),
            dones=torch.from_numpy(result.done.astype(np.float32)),
            scores=torch.from_numpy(result.score.copy()),
        )
        if result.done.any():
            seed_cursor += args.num_envs * args.seed_stride
            env.reset_done(result.done, seed_cursor, args.seed_stride)
        obs = env.obs
    stored = buffer.as_dict()
    with torch.inference_mode(), _autocast(device):
        next_features = _tensor(obs["features"], device)
        next_values = value_fn(next_features).squeeze(-1).float().cpu()
        flat_features = stored["features"].flatten(0, 1)
        # FlashAttention caps batch grid dim at 65535; chunking also keeps peak VRAM small.
        value_chunks = [
            value_fn(chunk.to(device)).squeeze(-1).float().cpu()
            for chunk in flat_features.split(8192)
        ]
        values = torch.cat(value_chunks, dim=0)
    values = values.reshape(args.rollout_steps, args.num_envs)
    rewards = scaler.scale(stored["rewards"]) if scaler is not None else stored["rewards"]
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros(args.num_envs)
    for t in reversed(range(args.rollout_steps)):
        nv = next_values if t == args.rollout_steps - 1 else values[t + 1]
        nonterminal = 1.0 - stored["dones"][t]
        gae = (
            rewards[t]
            + args.gamma * nv * nonterminal
            - values[t]
            + args.gamma * args.gae_lambda * nonterminal * gae
        )
        advantages[t] = gae
    return stored | {
        "scaled_rewards": rewards,
        "values": values,
        "advantages": advantages,
        "returns": advantages + values,
    }, seed_cursor


def update_model(
    model: nn.Module,
    raw_model: PPOModel,
    optimizer: Any,
    rollout: dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
    master: FP32MasterWeights,
    proximal: PolicyEWMA | None,
    proximal_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    entropy_coef: float | None = None,
) -> dict[str, float]:
    active_entropy_coef = args.entropy_coef if entropy_coef is None else entropy_coef
    features = rollout["features"].flatten(0, 1).to(device)
    masks = rollout["masks"].flatten(0, 1).to(device)
    actions = rollout["actions"].flatten().to(device)
    old_logprob = rollout["logprobs"].flatten().to(device)
    advantages = _compute_advantages(rollout, args, device)
    returns = rollout["returns"].flatten().to(device)
    totals = {
        key: 0.0
        for key in (
            "policy_loss",
            "value_loss",
            "entropy",
            "clip_frac",
            "total_loss",
            "weighted_policy_loss",
            "weighted_value_loss",
            "entropy_loss",
        )
    }
    norm_entropy_acc = NormalizedEntropyAccumulator()
    grad_norm = 0.0
    count = 0
    for _ in range(args.epochs):
        for indices in torch.randperm(features.shape[0], device=device).split(args.minibatch_size):
            with _autocast(device):
                logits, values = model(features[indices])
            dist = Categorical(logits=logits.float().masked_fill(~masks[indices], -1e9))
            proximal_lp = None
            if proximal is not None:
                active_proximal = proximal_fn if proximal_fn is not None else proximal.model
                with torch.inference_mode(), _autocast(device):
                    pl = active_proximal(features[indices])
                with torch.inference_mode():
                    proximal_lp = Categorical(
                        logits=pl.float().masked_fill(~masks[indices], -1e9)
                    ).log_prob(actions[indices])
            result = policy_surrogate(
                new_logprob=dist.log_prob(actions[indices]),
                behavior_logprob=old_logprob[indices],
                advantages=advantages[indices],
                clip=args.clip,
                proximal_logprob=proximal_lp,
                max_abs_log_ratio=20.0 if isinstance(optimizer, HybridModularOptimizer) else None,
                target_kl=args.modula_target_kl
                if isinstance(optimizer, HybridModularOptimizer)
                else None,
            )
            if result.loss is None or result.stop_reason is not None:
                continue
            value_loss = 0.5 * (values.float() - returns[indices]).square().mean()
            raw_entropy = dist.entropy()
            entropy = raw_entropy.mean()
            norm_entropy = norm_entropy_acc.add(raw_entropy, masks[indices])
            use_normalized_entropy = (
                args.normalized_entropy or args.entropy_target_start is not None
            )
            entropy_term = norm_entropy if use_normalized_entropy else entropy
            loss = result.loss + args.value_coef * value_loss - active_entropy_coef * entropy_term
            raw_model.zero_grad(set_to_none=True)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            master.copy_gradients_from_model()
            if isinstance(optimizer, HybridModularOptimizer):
                grad_norm = optimizer.validate_gradients()
            else:
                grad_norm = float(nn.utils.clip_grad_norm_(master.parameters, args.max_grad_norm))
            optimizer.step()
            master.copy_master_to_model()
            if proximal is not None:
                proximal.update(raw_model.policy)
            totals["policy_loss"] += float(result.loss.item())
            totals["value_loss"] += float(value_loss.item())
            totals["entropy"] += float(entropy.item())
            if result.clipping_ratio is not None:
                totals["clip_frac"] += float(
                    ((result.clipping_ratio - 1).abs() > args.clip).float().mean().item()
                )
            totals["total_loss"] += float(loss.item())
            totals["weighted_policy_loss"] += float(result.loss.item())
            totals["weighted_value_loss"] += float((args.value_coef * value_loss).item())
            totals["entropy_loss"] += float((-active_entropy_coef * entropy_term).item())
            count += 1
    return (
        {key: value / max(count, 1) for key, value in totals.items()}
        | norm_entropy_acc.stats()
        | {"grad_norm": grad_norm}
        | optimizer_metrics(optimizer)
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resume-dir", type=Path, default=argparse.SUPPRESS)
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
        "--no-wandb", dest="wandb_enabled", action="store_false", default=argparse.SUPPRESS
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
        "--wandb-tag", dest="wandb_tags", action="append", default=argparse.SUPPRESS
    )
    cli = vars(parser.parse_args(argv))
    config_path = cli.pop("config", None)
    resume_dir = cli.pop("resume_dir", None)
    config = resolve_config(
        DEFAULT_CONFIG,
        cli_values=cli,
        config_path=config_path,
        resume_dir=resume_dir,
        allowed_resume_override_keys={
            "total_steps",
            "lr",
            "lr_warmup",
            "lr_warmup_fraction",
            "lr_min_ratio",
            "entropy_coef",
            "entropy_coef_end",
            *ENTROPY_RESUME_OVERRIDE_KEYS,
            "epochs",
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
    if config["num_envs"] <= 0 or config["rollout_steps"] <= 0 or config["minibatch_size"] <= 0:
        raise ValueError("num_envs, rollout_steps, and minibatch_size must be positive")
    if config["checkpoint_interval_updates"] <= 0:
        raise ValueError("checkpoint_interval_updates must be positive")
    if not 0.0 < config["lr_warmup_fraction"] <= 1.0:
        raise ValueError("lr_warmup_fraction must be in (0, 1]")
    if not 0.0 < config["lr_min_ratio"] <= 1.0:
        raise ValueError("lr_min_ratio must be in (0, 1]")
    if config["seed_group_size"] <= 0 or config["num_envs"] % config["seed_group_size"] != 0:
        raise ValueError("seed_group_size must be positive and divide num_envs")
    if config["seed_group_size"] > 1:
        if config["seed_stride"] != 1:
            raise ValueError("seed_stride must be 1 when seed_group_size > 1")
        if config["seed_start"] % config["seed_group_size"] != 0:
            raise ValueError(
                "seed_start must be a multiple of seed_group_size when seed_group_size > 1"
            )
    if not 0.0 <= config["grpo_weight"] <= 1.0:
        raise ValueError("grpo_weight must be in [0, 1]")
    if (
        config["grpo_weight"] > 0.0
        and config["seed_group_size"] > 1
        and config["rollout_steps"] != EPISODE_STEPS
    ):
        raise ValueError(f"rollout_steps must equal {EPISODE_STEPS} when GRPO is enabled")
    if config["adv_norm_floor"] <= 0.0:
        raise ValueError("adv_norm_floor must be positive")
    build_entropy_controller(config)
    return argparse.Namespace(**config)


def _load_ewma_state(proximal: PolicyEWMA, state: Mapping[str, Any]) -> None:
    """Load PolicyEWMA state, translating legacy ProximalPolicyEWMA checkpoint keys."""
    if "weight" not in state and "total_weight" in state:
        state = {
            "center_of_mass": state["center_of_mass"],
            "weight": state["total_weight"],
            "age": state["weighted_age"],
            "parameters": state["master_parameters"],
        }
    proximal.load_state_dict(state)


def main() -> None:
    args = parse_args()
    args.run_dir = prepare_run_dir(artifact_dir=args.artifact_dir, resume_dir=args.resume_dir)
    device = torch.device(args.device)
    torch.manual_seed(args.seed_start)
    np.random.seed(args.seed_start)
    raw_model = create_model(args, device)
    master = FP32MasterWeights(raw_model)
    optimizer = build_optimizer(model=raw_model, master_weights=master, config=vars(args))
    if (
        isinstance(optimizer, HybridModularOptimizer)
        and args.modula_initialize
        and args.resume_dir is None
    ):
        optimizer.initialize_modular_parameters()
        master.copy_master_to_model()
    proximal = PolicyEWMA(raw_model.policy, args.proximal_ewma_com) if args.proximal_ewma else None
    scaler = RunningRewardScaler() if args.reward_scale else None
    entropy_controller = build_entropy_controller(vars(args))
    global_step = update = 0
    if args.resume_dir is not None:
        checkpoint = load_latest_training_checkpoint(
            args.resume_dir, model=raw_model, optimizer=optimizer, device=device
        )
        global_step, update = checkpoint.progress.global_step, checkpoint.progress.update
        master.load_state_dict(checkpoint.extras["master_weights"])
        master.copy_master_to_model()
        if proximal is not None and checkpoint.extras.get("proximal_policy_ewma") is not None:
            _load_ewma_state(proximal, checkpoint.extras["proximal_policy_ewma"])
        if scaler is not None and checkpoint.extras.get("reward_scaler") is not None:
            scaler.load_state_dict(checkpoint.extras["reward_scaler"])
        if (
            entropy_controller is not None
            and checkpoint.extras.get("entropy_controller") is not None
        ):
            entropy_controller.load_state_dict(checkpoint.extras["entropy_controller"])
    env = RustVecEnv(
        cargo_server_command(RL_TOOLS_MANIFEST),
        args.num_envs,
        config={"seed_group_size": args.seed_group_size},
        workers=args.env_workers,
        seed_start=args.seed_start,
        seed_stride=args.seed_stride,
        cwd=ROOT,
    )
    if isinstance(optimizer, HybridModularOptimizer) and device.type == "cuda":
        optimizer.enable_cuda_graph()
    model: nn.Module = cast(nn.Module, torch.compile(raw_model)) if args.compile else raw_model
    policy_fn: Callable[[torch.Tensor], torch.Tensor] = (
        cast(Callable[[torch.Tensor], torch.Tensor], torch.compile(raw_model.policy))
        if args.compile
        else raw_model.policy
    )
    value_fn: Callable[[torch.Tensor], torch.Tensor] = (
        cast(Callable[[torch.Tensor], torch.Tensor], torch.compile(raw_model.value))
        if args.compile
        else raw_model.value
    )
    proximal_fn: Callable[[torch.Tensor], torch.Tensor] | None = (
        None
        if proximal is None
        else (
            cast(Callable[[torch.Tensor], torch.Tensor], torch.compile(proximal.model))
            if args.compile
            else proximal.model
        )
    )
    buffer = _make_buffer(args)
    saved_config = config_for_save(vars(args), runtime_keys=RUNTIME_KEYS)
    wandb_run = None
    started = time.time()
    seed_cursor = args.seed_start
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
            learning_rate = _learning_rate(args, global_step)
            entropy_coef = (
                entropy_controller.coef
                if entropy_controller is not None
                else _entropy_coef(args, global_step)
            )
            _set_optimizer_lr(optimizer, learning_rate)
            rollout, seed_cursor = collect_rollout(
                policy_fn, value_fn, env, args, device, scaler, seed_cursor, buffer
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
                proximal_fn,
                entropy_coef=entropy_coef,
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
            checkpoint_path = None
            if update % args.checkpoint_interval_updates == 0 or global_step >= args.total_steps:
                checkpoint_path = save_training_checkpoint(
                    args.run_dir,
                    model=raw_model,
                    optimizer=optimizer,
                    config=saved_config,
                    progress=TrainingProgress(global_step=global_step, update=update),
                    extras={
                        "master_weights": master.state_dict(),
                        "proximal_policy_ewma": None if proximal is None else proximal.state_dict(),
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
                update_stats=stats | {"learning_rate": learning_rate},
            )
            metrics |= entropy_metrics(
                stats, entropy_coef=entropy_coef, entropy_update=entropy_update
            )
            update_run_state(
                args.run_dir,
                global_step=global_step,
                update=update,
                wandb_run_id=None if wandb_run is None else wandb_run.id,
            )
            score_mean = metrics.get("episode/score_mean", float("nan"))
            print(
                f"update={update} step={global_step} "
                f"score_mean={score_mean:,.1f} lr={learning_rate:.6f} "
                f"fps={metrics['summary/fps']:.1f} entropy={stats['entropy']:.4f} "
                f"norm_ent={stats['normalized_entropy']:.4f} ent_coef={entropy_coef:.6f} "
                f"checkpoint={checkpoint_path}",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log(metrics, step=global_step)
    finally:
        env.close()
        finish_wandb(wandb_run)


if __name__ == "__main__":
    main()
