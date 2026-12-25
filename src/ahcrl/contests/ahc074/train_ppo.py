"""AHC074 PPO-EWMA with Modula and independent actor/critic networks."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from ahcrl.training import (
    FP32MasterWeights,
    HybridModularOptimizer,
    RolloutBuffer,
    RolloutFieldSpec,
    RunningRewardScaler,
    TrainingProgress,
    TrainingSeedCursor,
    WandbConfig,
    append_evaluation_record,
    build_completed_episode_score_metrics,
    build_evaluation_metrics,
    build_optimizer,
    config_for_save,
    finish_wandb,
    init_wandb,
    load_initial_model,
    load_latest_training_checkpoint,
    optimizer_metrics,
    prepare_run_dir,
    resolve_config,
    save_training_checkpoint,
    update_run_state,
    write_config,
)
from ahcrl.training.ppo import policy_surrogate

from .encoder import OBSERVATION_NAMES
from .evaluate import ROOT, Observation, evaluate, make_env, observation_tensors
from .inference import NNUEInference
from .model import ARCHITECTURE, PPOModel, validate_checkpoint
from .ppo_metrics import PolicyMetrics, value_metrics
from .ppo_state import PolicyEWMA

DEFAULT_CONFIG: dict[str, Any] = {
    "env_workers": 0,
    "num_envs": 256,
    "total_steps": 20_000_000,
    "rollout_steps": 128,
    "seed_start": 0,
    "seed_stride": 1,
    "device": "auto",
    "compile": True,
    "cpu_threads": 1,
    "artifact_dir": str(ROOT / "contests/ahc-074/artifacts/ppo"),
    "checkpoint_interval_updates": 40,
    "optimizer": "modula",
    "lr": 0.0005,
    "weight_decay": 0.0,
    "modula_momentum": 0.95,
    "modula_nesterov": False,
    "modula_initialize": True,
    "modula_project": False,
    "modula_diagnostics_interval": 100,
    "gamma": 1.0,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "epochs": 1,
    "minibatch_size": 1024,
    "entropy_coef": 0.001,
    "value_coef": 0.5,
    "max_grad_norm": 0.5,
    "target_kl": 0.03,
    "max_abs_log_ratio": 20.0,
    "proximal_ewma": True,
    "proximal_ewma_com": 256.0,
    "reward_scale": True,
    "design_iterations": 40_000,
    "design_beam_depth": 4,
    "shaping_coef": 1.0,
    "max_moves_per_order": 384,
    "model_architecture": ARCHITECTURE,
    "model_accumulator_dim": 256,
    "model_hidden_dim": 32,
    "eval_enabled": True,
    "eval_seed_start": 1000000,
    "eval_seed_num": 4,
    "eval_seed_stride": 1,
    "eval_num_envs": 4,
    "eval_temperature": 0.0,
    "eval_interval_updates": 40,
    "wandb_enabled": True,
    "wandb_project": "ahcrl-meta-ahc074",
    "wandb_entity": None,
    "wandb_name": "ahc074-ppo-modula",
    "wandb_mode": "online",
    "wandb_tags": ["ahc074", "ppo", "modula"],
}
RUNTIME_KEYS = {"resume_dir", "init_checkpoint", "config"}
RESUME_OVERRIDES = {
    "total_steps",
    "device",
    "compile",
    "cpu_threads",
    "env_workers",
    "artifact_dir",
    "checkpoint_interval_updates",
} | {key for key in DEFAULT_CONFIG if key.startswith(("eval_", "wandb_"))}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resume-dir", type=Path)
    parser.add_argument("--init-checkpoint", type=Path)
    for key, default in DEFAULT_CONFIG.items():
        option = "--" + key.replace("_", "-")
        if isinstance(default, bool):
            parser.add_argument(
                option, action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS
            )
        elif isinstance(default, list):
            parser.add_argument(option, nargs="*", default=argparse.SUPPRESS)
        else:
            kind = str if default is None else type(default)
            parser.add_argument(option, type=kind, default=argparse.SUPPRESS)
    cli = vars(parser.parse_args(argv))
    path, resume = cli.pop("config"), cli.pop("resume_dir")
    initial = cli.pop("init_checkpoint")
    if resume is not None and initial is not None:
        parser.error("--resume-dir and --init-checkpoint are mutually exclusive")
    config = resolve_config(
        DEFAULT_CONFIG,
        cli_values=cli,
        config_path=path,
        resume_dir=resume,
        allowed_resume_override_keys=RESUME_OVERRIDES,
        path_keys=("artifact_dir",),
    )
    for key in (
        "num_envs",
        "total_steps",
        "rollout_steps",
        "cpu_threads",
        "checkpoint_interval_updates",
        "epochs",
        "minibatch_size",
        "model_accumulator_dim",
        "model_hidden_dim",
        "eval_seed_num",
        "eval_seed_stride",
        "eval_num_envs",
        "eval_interval_updates",
        "modula_diagnostics_interval",
        "seed_stride",
        "max_moves_per_order",
    ):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("seed_start", "eval_seed_start", "env_workers"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if config["optimizer"] != "modula" or config["weight_decay"] != 0 or config["gamma"] != 1:
        raise ValueError("AHC074 requires Modula, weight_decay=0, gamma=1")
    for key in (
        "lr",
        "clip",
        "max_grad_norm",
        "target_kl",
        "max_abs_log_ratio",
        "proximal_ewma_com",
    ):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    for key in ("shaping_coef", "entropy_coef", "value_coef", "eval_temperature"):
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if not 0 <= config["modula_momentum"] < 1 or not 0 <= config["gae_lambda"] <= 1:
        raise ValueError("invalid momentum or gae_lambda")
    if config["max_moves_per_order"] > 384:
        raise ValueError("max_moves_per_order must not exceed 384")
    if type(config["design_iterations"]) is not int or config["design_iterations"] < 0:
        raise ValueError("design_iterations must be nonnegative")
    if type(config["design_beam_depth"]) is not int or not 0 <= config["design_beam_depth"] <= 4:
        raise ValueError("design_beam_depth must be in 0..=4")
    if config["model_architecture"] != ARCHITECTURE:
        raise ValueError("model_architecture must be staircase_local_nnue_v1")
    if not isinstance(config["wandb_tags"], list) or any(
        not isinstance(tag, str) for tag in config["wandb_tags"]
    ):
        raise ValueError("wandb_tags must be a list of strings")
    return argparse.Namespace(**config, resume_dir=resume, init_checkpoint=initial)


def advantages_and_returns(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    bootstrap: torch.Tensor,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros_like(bootstrap)
    for step in reversed(range(len(rewards))):
        following = bootstrap if step == len(rewards) - 1 else values[step + 1]
        live = (~dones[step]).float()
        delta = rewards[step] + following * live - values[step]
        carry = delta + gae_lambda * live * carry
        advantages[step] = carry
    return advantages, advantages + values


def completed_order_metrics(completed_counts: list[list[int]]) -> dict[str, float]:
    """Summarize orders only for episodes completed in the current rollout."""
    if not completed_counts:
        return {}
    counts = np.asarray(completed_counts, dtype=np.float64)
    successes = counts[:, 2] - counts[:, 0]
    rates = successes / counts[:, 2]
    metrics = {
        "episode/mistakes_mean": float(counts[:, 0].mean()),
        "episode/moves_mean": float(counts[:, 1].mean()),
        "episode/inference_calls_mean": float(counts[:, 3].mean()),
        "episode/order_success_count_sum": float(successes.sum()),
    }
    for name, values in (("order_success_count", successes), ("order_success_rate", rates)):
        for statistic, value in (
            ("mean", values.mean()),
            ("min", values.min()),
            ("max", values.max()),
            ("std", values.std()),
        ):
            metrics[f"episode/{name}_{statistic}"] = float(value)
    return metrics


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    config = config_for_save(vars(args), runtime_keys=RUNTIME_KEYS)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed_start)
    np.random.seed(args.seed_start % (2**32))
    device = torch.device(args.device)
    model = PPOModel(args.model_accumulator_dim, args.model_hidden_dim).to(device)
    masters = FP32MasterWeights(model)
    optimizer = build_optimizer(model=model, master_weights=masters, config=config)
    assert isinstance(optimizer, HybridModularOptimizer)
    if args.modula_initialize and args.resume_dir is None and args.init_checkpoint is None:
        optimizer.initialize_modular_parameters()
        masters.copy_master_to_model()
    if args.init_checkpoint:
        validate_checkpoint(
            torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        )
        load_initial_model(args.init_checkpoint, model=model, device=device)
        masters.copy_model_to_master()
    runtime = NNUEInference(model.policy, model.critic, compile=args.compile)
    scaler = RunningRewardScaler(epsilon=1.0)
    cursor = TrainingSeedCursor(args.seed_start, args.seed_stride)
    global_step = update = 0
    restored_ewma = None
    if args.resume_dir:
        saved = load_latest_training_checkpoint(
            args.resume_dir,
            model=model,
            optimizer=optimizer,
            device=device,
        )
        masters.load_state_dict(saved.extras["master_weights"])
        masters.copy_master_to_model()
        scaler.load_state_dict(saved.extras["reward_scaler"])
        cursor = TrainingSeedCursor.from_checkpoint(
            saved,
            seed_start=args.seed_start,
            seed_stride=args.seed_stride,
        )
        global_step, update = saved.progress.global_step, saved.progress.update
        restored_ewma = saved.extras["ewma"]
        if device.type == "cuda" and saved.extras.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(saved.extras["cuda_rng"])
    ewma = PolicyEWMA(model.policy, args.proximal_ewma_com) if args.proximal_ewma else None
    if ewma is not None and restored_ewma is not None:
        ewma.load_state_dict(restored_ewma)
    run_dir = prepare_run_dir(artifact_dir=args.artifact_dir, resume_dir=None)
    write_config(run_dir, config)
    run = init_wandb(
        WandbConfig(
            args.wandb_enabled,
            args.wandb_project,
            args.wandb_entity,
            args.wandb_name,
            args.wandb_mode,
            args.wandb_tags,
        ),
        resolved_config=config,
        run_id=None,
    )
    print(f"run_dir={run_dir}", flush=True)
    # Distribution sampling stays outside compiled graphs. All model parameters are FP32.
    actor_forward = (
        torch.compile(model.policy.evaluate_actions)
        if args.compile
        else model.policy.evaluate_actions
    )
    critic_forward = torch.compile(model.critic) if args.compile else model.critic
    proximal_forward = (
        torch.compile(ewma.model.evaluate_actions)
        if args.compile and ewma is not None
        else ewma.model.evaluate_actions
        if ewma is not None
        else None
    )

    def save() -> Path:
        path = save_training_checkpoint(
            run_dir,
            model=model,
            optimizer=optimizer,
            config=config,
            progress=TrainingProgress(global_step, update),
            extras={
                "master_weights": masters.state_dict(),
                "reward_scaler": scaler.state_dict(),
                "seed_cursor": cursor.state_dict(),
                "ewma": None if ewma is None else ewma.state_dict(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "parent_run": str(args.resume_dir) if args.resume_dir else None,
            },
        )
        update_run_state(
            run_dir,
            global_step=global_step,
            update=update,
            wandb_run_id=None if run is None else run.id,
        )
        return path

    started = time.perf_counter()
    try:
        with make_env(
            config, args.num_envs, cursor.allocate_block(args.num_envs), cursor.seed_stride
        ) as env:
            tensors = observation_tensors(env.obs, device)
            fields = {
                name: RolloutFieldSpec(tuple(value.shape[1:]), value.dtype, torch.device("cpu"))
                for name, value in zip(OBSERVATION_NAMES, tensors, strict=True)
            }
            for name, dtype in (
                ("actions", torch.int64),
                ("logprob", torch.float32),
                ("values", torch.float32),
                ("rewards", torch.float32),
                ("dones", torch.bool),
                ("valid", torch.bool),
            ):
                fields[name] = RolloutFieldSpec((), dtype, torch.device("cpu"))
            buffer = RolloutBuffer(args.rollout_steps, args.num_envs, fields)
            pending_reset = np.zeros(args.num_envs, dtype=np.bool_)
            while global_step < args.total_steps:
                reset_start = time.perf_counter()
                if pending_reset.any():
                    env.reset_done(
                        pending_reset, cursor.allocate_block(args.num_envs), cursor.seed_stride
                    )
                reset_seconds = time.perf_counter() - reset_start
                active = np.ones(args.num_envs, dtype=np.bool_)
                buffer.reset()
                collection_start = time.perf_counter()
                completed_scores: list[int] = []
                completed_counts: list[list[int]] = []
                for step in range(args.rollout_steps):
                    tensors = observation_tensors(env.obs, device)
                    with torch.no_grad():
                        actions, logprob, values = runtime.sample(*tensors)
                        assert values is not None
                    if not torch.isfinite(logprob).all() or not torch.isfinite(values).all():
                        raise FloatingPointError("nonfinite rollout outputs")
                    result = env.step_mask(active, actions.cpu().numpy())
                    buffer.store(
                        step,
                        **dict(zip(OBSERVATION_NAMES, (t.cpu() for t in tensors), strict=True)),
                        actions=actions.cpu(),
                        logprob=logprob.cpu(),
                        values=values.cpu(),
                        rewards=torch.from_numpy(np.where(active, result.reward, 0.0)),
                        dones=torch.from_numpy(result.done | ~active),
                        valid=torch.from_numpy(active),
                    )
                    for index in np.flatnonzero(active & result.done):
                        completed_scores.append(int(result.score[index]))
                        completed_counts.append(result.metrics["counts"][index].tolist())
                    active &= ~result.done
                    if not active.any():
                        break
                pending_reset = ~active
                collection_seconds = time.perf_counter() - collection_start
                stored = buffer.as_dict(step + 1)
                valid = stored["valid"]
                with torch.no_grad():
                    bootstrap = critic_forward(*observation_tensors(env.obs, device)).cpu()
                bootstrap[torch.from_numpy(pending_reset)] = 0
                rewards = torch.zeros_like(stored["rewards"])
                rewards[valid] = (
                    scaler.scale(stored["rewards"][valid])
                    if args.reward_scale
                    else stored["rewards"][valid]
                )
                advantages, returns = advantages_and_returns(
                    rewards,
                    stored["values"],
                    stored["dones"],
                    bootstrap,
                    args.gae_lambda,
                )
                advantages = advantages[valid]
                advantages = (advantages - advantages.mean()) / advantages.std(
                    unbiased=False
                ).clamp_min(1e-8)
                returns = returns[valid]
                flat = {name: tensor[valid] for name, tensor in stored.items()}
                policy_losses: list[tuple[float, float]] = []
                value_losses: list[float] = []
                policy_stats = PolicyMetrics(args.clip)
                rollout_value_stats = value_metrics(flat["values"], returns)
                trained_samples = 0
                actor_trained_samples = 0
                optimizer_steps_before = optimizer.step_count
                update_start = time.perf_counter()
                stop_reason = None
                stop_metrics: dict[str, float] = {}
                for _ in range(args.epochs):
                    indices = torch.randperm(len(advantages))
                    for offset in range(0, len(indices), args.minibatch_size):
                        ids = indices[offset : offset + args.minibatch_size]
                        obs = cast(
                            Observation,
                            tuple(flat[name][ids].to(device) for name in OBSERVATION_NAMES),
                        )
                        actor_loss = None
                        if stop_reason is None:
                            acts = flat["actions"][ids].to(device)
                            behavior_logprob = flat["logprob"][ids].to(device)
                            new_logprob, entropy = actor_forward(*obs, acts)
                            with torch.no_grad():
                                proximal = (
                                    proximal_forward(*obs, acts)[0] if proximal_forward else None
                                )
                            surrogate = policy_surrogate(
                                new_logprob=new_logprob,
                                behavior_logprob=behavior_logprob,
                                advantages=advantages[ids].to(device),
                                clip=args.clip,
                                proximal_logprob=proximal,
                                max_abs_log_ratio=args.max_abs_log_ratio,
                                target_kl=args.target_kl,
                            )
                            stop_metrics = policy_stats.add(
                                surrogate, new_logprob, behavior_logprob, proximal
                            )
                            if surrogate.loss is None:
                                stop_reason = surrogate.stop_reason
                                assert stop_reason is not None
                            else:
                                actor_loss = surrogate.loss - args.entropy_coef * entropy.mean()
                                policy_losses.append(
                                    (float(surrogate.loss.detach()), float(entropy.mean().detach()))
                                )
                        predicted = critic_forward(*obs)
                        value_loss = (predicted - returns[ids].to(device)).square().mean()
                        loss = args.value_coef * value_loss
                        if actor_loss is not None:
                            loss = loss + actor_loss
                        if not torch.isfinite(loss):
                            raise FloatingPointError("nonfinite PPO loss")
                        model.zero_grad(set_to_none=True)
                        loss.backward()
                        masters.copy_gradients_from_model()
                        if masters.first_nonfinite_gradient() is not None:
                            raise FloatingPointError("nonfinite model gradient")
                        torch.nn.utils.clip_grad_norm_(
                            masters.parameters, args.max_grad_norm, error_if_nonfinite=True
                        )
                        optimizer.step()
                        trained_samples += len(ids)
                        masters.copy_master_to_model()
                        if actor_loss is not None:
                            actor_trained_samples += len(ids)
                            if ewma:
                                ewma.update(model.policy)
                        value_losses.append(float(value_loss.detach()))
                runtime.reset()
                valid_steps = int(valid.sum())
                global_step += valid_steps
                update += 1
                metrics: dict[str, Any] = {
                    "summary/cumulative_env_steps": global_step,
                    "train/update": update,
                    "train/lr": optimizer.lr,
                    "train/mean_reward": float(stored["rewards"][valid].mean()),
                    "rollout/valid_steps": valid_steps,
                    "rollout/padding_fraction": 1 - valid_steps / valid.numel(),
                    "rollout/completed_episodes": len(completed_scores),
                    "timing/reset_seconds": reset_seconds,
                    "train/next_seed_start": cursor.next_seed_start,
                    "train/optimizer_steps": optimizer.step_count,
                    "train/optimizer_steps_this_update": optimizer.step_count
                    - optimizer_steps_before,
                    "train/trained_samples": trained_samples,
                    "train/processed_fraction": trained_samples / (len(advantages) * args.epochs),
                    "train/actor_optimizer_steps_this_update": len(policy_losses),
                    "train/critic_optimizer_steps_this_update": len(value_losses),
                    "train/actor_processed_fraction": actor_trained_samples
                    / (len(advantages) * args.epochs),
                    "train/early_stopped": stop_reason is not None,
                    "rollout/scaled_reward_mean": float(rewards[valid].mean()),
                    "rollout/scaled_reward_std": float(rewards[valid].std(unbiased=False)),
                    "timing/collection_seconds": collection_seconds,
                    "timing/update_seconds": time.perf_counter() - update_start,
                    "timing/elapsed_seconds": time.perf_counter() - started,
                    **optimizer_metrics(optimizer),
                    **build_completed_episode_score_metrics(
                        torch.tensor(completed_scores),
                        torch.ones(len(completed_scores), dtype=torch.bool),
                    ),
                }
                metrics.update(rollout_value_stats)
                metrics.update(policy_stats.metrics())
                metrics.update(stop_metrics)
                metrics.update(completed_order_metrics(completed_counts))
                if value_losses:
                    metrics["loss/value"] = float(np.mean(value_losses))
                if policy_losses:
                    means = np.asarray(policy_losses).mean(0)
                    metrics.update(
                        zip(
                            ("loss/policy", "policy/entropy"),
                            means.tolist(),
                            strict=True,
                        )
                    )
                if ewma:
                    metrics["ppo/ewma_age"] = ewma.age / ewma.weight
                if stop_reason:
                    metrics["ppo/stop_reason"] = stop_reason
                final = global_step >= args.total_steps
                evaluating = args.eval_enabled and (
                    final or update % args.eval_interval_updates == 0
                )
                checkpoint = (
                    save()
                    if final or evaluating or update % args.checkpoint_interval_updates == 0
                    else None
                )
                if evaluating:
                    assert checkpoint is not None
                    result, details = evaluate(config, model.policy, device)
                    metrics.update(
                        build_evaluation_metrics(result, temperature=args.eval_temperature)
                    )
                    metrics.update({k: v for k, v in details.items() if k != "seed_counts"})
                    append_evaluation_record(
                        run_dir,
                        global_step=global_step,
                        update=update,
                        checkpoint_path=checkpoint,
                        evaluation_config={
                            "design_iterations": args.design_iterations,
                            "design_beam_depth": args.design_beam_depth,
                            "max_moves_per_order": args.max_moves_per_order,
                            "temperature": args.eval_temperature,
                            **details,
                        },
                        result=result,
                    )
                with (run_dir / "metrics.jsonl").open("a") as file:
                    file.write(json.dumps(metrics) + "\n")
                if run is not None:
                    run.log(metrics)
                print(json.dumps(metrics), flush=True)
            if global_step == 0 or args.total_steps <= global_step:
                save()
    finally:
        finish_wandb(run)
    return run_dir


if __name__ == "__main__":
    main()
