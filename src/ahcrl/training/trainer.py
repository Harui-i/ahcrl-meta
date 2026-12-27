"""Reusable PPO-EWMA training loop for short and long AHC contests."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from ahcrl.envs import RustVecEnv, cargo_server_command
from ahcrl.training.checkpoint import (
    TrainingProgress,
    load_initial_model,
    load_latest_training_checkpoint,
    save_training_checkpoint,
)
from ahcrl.training.config import config_for_save, resolve_config
from ahcrl.training.entropy import (
    ENTROPY_CONFIG_DEFAULTS,
    ENTROPY_FLOAT_OPTIONAL_KEYS,
    ENTROPY_RESUME_OVERRIDE_KEYS,
    NormalizedEntropyAccumulator,
    build_entropy_controller,
    entropy_metrics,
)
from ahcrl.training.evaluation import (
    append_evaluation_record,
    build_evaluation_metrics,
    evaluate_fixed_seeds,
)
from ahcrl.training.ewma import PolicyEWMA
from ahcrl.training.metrics import build_standard_ppo_metrics
from ahcrl.training.optimizer import (
    FP32MasterWeights,
    HybridModularOptimizer,
    build_optimizer,
    optimizer_metrics,
)
from ahcrl.training.ppo import PolicyUpdateMetrics, compute_gae, policy_surrogate
from ahcrl.training.reward_scaling import RunningRewardScaler
from ahcrl.training.rollout import RolloutBuffer, RolloutFieldSpec
from ahcrl.training.run import get_wandb_run_id, prepare_run_dir, update_run_state, write_config
from ahcrl.training.seed_cursor import TrainingSeedCursor
from ahcrl.training.wandb import WandbConfig, finish_wandb, init_wandb

BEST_CHECKPOINT_NAME = "checkpoint_best.pt"
RUNTIME_KEYS = frozenset({"run_dir", "resume_dir", "init_checkpoint"})
WANDB_KEYS = frozenset(
    {
        "wandb_enabled",
        "wandb_project",
        "wandb_entity",
        "wandb_name",
        "wandb_mode",
        "wandb_tags",
    }
)

DEFAULT_PPO_CONFIG: dict[str, Any] = {
    "num_envs": 64,
    "env_workers": 0,
    "total_steps": 5_000_000,
    "rollout_steps": 64,
    "seed_start": 0,
    "seed_stride": 1,
    "device": "auto",
    "compile": True,
    "amp_bf16": True,
    "cpu_threads": 1,
    "artifact_dir": "artifacts/ppo",
    "checkpoint_interval_updates": 20,
    "optimizer": "modula",
    "lr": 0.0005,
    "weight_decay": 0.0,
    "modula_momentum": 0.95,
    "modula_nesterov": False,
    "modula_initialize": True,
    "modula_project": False,
    "modula_diagnostics_interval": 100,
    "modula_cuda_graph": False,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "epochs": 1,
    "minibatch_size": 1024,
    "entropy_coef": 0.001,
    **ENTROPY_CONFIG_DEFAULTS,
    "value_coef": 0.5,
    "max_grad_norm": 0.5,
    "target_kl": 0.03,
    "max_abs_log_ratio": 20.0,
    "proximal_ewma": True,
    "proximal_ewma_com": 256.0,
    "reward_scale": True,
    "eval_enabled": True,
    "eval_seed_start": 1_000_000,
    "eval_seed_num": 16,
    "eval_seed_stride": 1,
    "eval_num_envs": 16,
    "eval_temperature": 0.0,
    "eval_interval_updates": 20,
    "eval_objective": "max",
    "wandb_enabled": False,
    "wandb_project": "ahcrl-meta",
    "wandb_entity": None,
    "wandb_name": None,
    "wandb_mode": "online",
    "wandb_tags": [],
}

DEFAULT_RESUME_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "total_steps",
        "num_envs",
        "env_workers",
        "device",
        "compile",
        "cpu_threads",
        "lr",
        "epochs",
        "checkpoint_interval_updates",
        "eval_enabled",
        "eval_seed_start",
        "eval_seed_num",
        "eval_seed_stride",
        "eval_num_envs",
        "eval_temperature",
        "eval_interval_updates",
        "eval_objective",
        *ENTROPY_RESUME_OVERRIDE_KEYS,
        *WANDB_KEYS,
    }
)


def parse_ppo_args(
    defaults: Mapping[str, Any] | None = None,
    argv: list[str] | None = None,
    *,
    allowed_resume_override_keys: frozenset[str] = DEFAULT_RESUME_OVERRIDE_KEYS,
    path_keys: Sequence[str] = ("artifact_dir",),
) -> argparse.Namespace:
    """Parse CLI + TOML + resume config for a PPO trainer."""
    merged_defaults = dict(DEFAULT_PPO_CONFIG)
    if defaults is not None:
        merged_defaults.update(defaults)

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--resume-dir", type=Path, default=argparse.SUPPRESS)
    parser.add_argument("--init-checkpoint", type=Path, default=argparse.SUPPRESS)

    for key, default in merged_defaults.items():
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
        elif isinstance(default, list):
            parser.add_argument(option, dest=key, nargs="*", default=argparse.SUPPRESS)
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
        merged_defaults,
        cli_values=cli,
        config_path=config_path,
        resume_dir=resume_dir,
        allowed_resume_override_keys=allowed_resume_override_keys,
        path_keys=path_keys,
    )
    config["resume_dir"] = resume_dir
    config["init_checkpoint"] = init_checkpoint
    _validate_ppo_config(config)
    return argparse.Namespace(**config)


def _validate_ppo_config(config: Mapping[str, Any]) -> None:
    for key in (
        "num_envs",
        "total_steps",
        "rollout_steps",
        "checkpoint_interval_updates",
        "epochs",
        "minibatch_size",
        "cpu_threads",
        "seed_stride",
        "modula_diagnostics_interval",
    ):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{key} must be a positive integer, got {value!r}")
    for key in ("seed_start", "env_workers"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{key} must be a non-negative integer, got {value!r}")
    if config["eval_enabled"]:
        for key in ("eval_seed_num", "eval_seed_stride", "eval_num_envs", "eval_interval_updates"):
            value = config[key]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{key} must be a positive integer, got {value!r}")
        if str(config["eval_objective"]).lower() not in {"max", "min"}:
            raise ValueError(
                f"eval_objective must be 'max' or 'min', got {config['eval_objective']!r}"
            )
        if not math.isfinite(float(config["eval_temperature"])) or config["eval_temperature"] < 0:
            raise ValueError("eval_temperature must be finite and non-negative")
    build_entropy_controller(config)


def load_init_weights(path: Path, *, model: nn.Module, device: torch.device) -> None:
    """Load initial weights from either a PPO checkpoint or a policy-only BC checkpoint."""
    payload = torch.load(path, map_location=device, weights_only=False)
    if isinstance(payload, dict) and "format_version" in payload and "model" in payload:
        load_initial_model(path, model=model, device=device)
        return
    if isinstance(payload, dict) and "policy" in payload and hasattr(model, "policy"):
        cast(nn.Module, model.policy).load_state_dict(payload["policy"], strict=True)
        return
    if isinstance(payload, dict) and "model" in payload:
        model.load_state_dict(payload["model"], strict=True)
        return
    raise ValueError(f"unsupported init checkpoint format: {path}")


def _bf16_autocast(args: argparse.Namespace, device: torch.device) -> torch.autocast:
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=bool(args.amp_bf16) and device.type == "cuda",
    )


def _resolve_mask_key(env: Any, mask_key: str | None) -> str | None:
    if mask_key is None:
        return None
    spec_names = {spec.name for spec in env.observation_specs}
    if mask_key == "auto":
        for candidate in ("action_mask", "mask"):
            if candidate in spec_names:
                return candidate
        return None
    if mask_key not in spec_names:
        raise ValueError(f"mask_key {mask_key!r} not found in observation_specs: {spec_names}")
    return mask_key


def _resolve_obs_keys(
    env: Any,
    model: nn.Module,
    obs_keys: Sequence[str] | None,
    mask_key: str | None,
) -> tuple[str, ...]:
    if obs_keys is not None:
        return tuple(obs_keys)
    declared = getattr(model, "obs_keys", None)
    if declared is not None:
        return tuple(declared)
    return tuple(spec.name for spec in env.observation_specs if spec.name != mask_key)


def _obs_to_tensors(
    obs: Mapping[str, np.ndarray],
    obs_keys: Sequence[str],
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    return tuple(torch.from_numpy(obs[key].copy()).to(device=device) for key in obs_keys)


def _mask_to_tensor(
    obs: Mapping[str, np.ndarray],
    mask_key: str | None,
    device: torch.device,
) -> torch.Tensor | None:
    if mask_key is None:
        return None
    return torch.from_numpy(obs[mask_key].copy()).to(device=device, dtype=torch.bool)


def _masked_logits(logits: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    values = logits.float()
    if mask is None:
        return values
    return values.masked_fill(~mask, -1e9)


def _is_better_score(score: float, best: float | None, objective: str) -> bool:
    if best is None:
        return True
    return score > best if objective == "max" else score < best


def run_ppo(
    *,
    model_factory: Callable[[argparse.Namespace], nn.Module],
    manifest_path: Path | None = None,
    env_factory: Callable[[int, int, int, argparse.Namespace], Any] | None = None,
    env_config_factory: Callable[[argparse.Namespace], dict[str, Any]] | None = None,
    contest_defaults: Mapping[str, Any] | None = None,
    obs_keys: Sequence[str] | None = None,
    mask_key: str | None = "auto",
    extra_metrics_fn: Callable[
        [dict[str, torch.Tensor], argparse.Namespace], dict[str, float | int]
    ]
    | None = None,
    cwd: Path | None = None,
    argv: list[str] | None = None,
) -> Path:
    """Run the standard PPO-EWMA training loop and return the run directory."""
    if manifest_path is None and env_factory is None:
        raise ValueError("either manifest_path or env_factory must be provided")

    args = parse_ppo_args(defaults=contest_defaults, argv=argv)
    torch.set_num_threads(args.cpu_threads)
    args.run_dir = prepare_run_dir(artifact_dir=args.artifact_dir, resume_dir=args.resume_dir)
    device = torch.device(args.device)
    seed_cursor = TrainingSeedCursor(args.seed_start, args.seed_stride)
    torch.manual_seed(args.seed_start)
    np.random.seed(args.seed_start % (1 << 32))

    raw_model = model_factory(args).to(device)
    if not hasattr(raw_model, "policy") or not hasattr(raw_model, "value"):
        raise TypeError("PPO model must expose separate .policy and .value nn.Module attributes")
    raw_policy = cast(nn.Module, raw_model.policy)
    raw_value = cast(nn.Module, raw_model.value)

    learnable_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    policy_params = sum(p.numel() for p in raw_policy.parameters() if p.requires_grad)
    print(
        f"run_dir={args.run_dir} device={device} params={learnable_params:,} "
        f"(policy={policy_params:,})",
        flush=True,
    )

    if args.init_checkpoint is not None:
        load_init_weights(args.init_checkpoint, model=raw_model, device=device)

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
    if (
        isinstance(optimizer, HybridModularOptimizer)
        and args.modula_cuda_graph
        and device.type == "cuda"
    ):
        optimizer.enable_cuda_graph()

    proximal = PolicyEWMA(raw_policy, args.proximal_ewma_com) if args.proximal_ewma else None
    scaler = RunningRewardScaler() if args.reward_scale else None
    entropy_controller = build_entropy_controller(vars(args))

    global_step = 0
    update = 0
    best_eval_score: float | None = None

    if args.resume_dir is not None:
        checkpoint = load_latest_training_checkpoint(
            args.resume_dir, model=raw_model, optimizer=optimizer, device=device
        )
        if isinstance(optimizer, torch.optim.Optimizer):
            for param_group in optimizer.param_groups:
                param_group["lr"] = float(args.lr)
        global_step = checkpoint.progress.global_step
        update = checkpoint.progress.update
        seed_cursor = TrainingSeedCursor.from_checkpoint(
            checkpoint, seed_start=args.seed_start, seed_stride=args.seed_stride
        )
        if checkpoint.extras.get("master_weights") is not None:
            master.load_state_dict(checkpoint.extras["master_weights"])
            master.copy_master_to_model()
        else:
            master.copy_model_to_master()
        if proximal is not None and checkpoint.extras.get("proximal_policy_ewma") is not None:
            proximal.load_state_dict(checkpoint.extras["proximal_policy_ewma"])
        if scaler is not None and checkpoint.extras.get("reward_scaler") is not None:
            scaler.load_state_dict(checkpoint.extras["reward_scaler"])
        if (
            entropy_controller is not None
            and checkpoint.extras.get("entropy_controller") is not None
        ):
            entropy_controller.load_state_dict(checkpoint.extras["entropy_controller"])
        if checkpoint.extras.get("best_eval_score") is not None:
            best_eval_score = float(checkpoint.extras["best_eval_score"])
        if device.type == "cuda" and checkpoint.extras.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(
                [
                    state.to(device="cpu", dtype=torch.uint8)
                    for state in checkpoint.extras["cuda_rng"]
                ]
            )

    def make_env(num_envs: int, seed_start: int, seed_stride: int) -> Any:
        if env_factory is not None:
            return env_factory(num_envs, seed_start, seed_stride, args)
        assert manifest_path is not None
        env_config = {} if env_config_factory is None else env_config_factory(args)
        return RustVecEnv(
            cargo_server_command(manifest_path),
            num_envs,
            config=env_config,
            workers=args.env_workers,
            seed_start=seed_start,
            seed_stride=seed_stride,
            cwd=cwd,
        )

    policy_fn: Callable[..., torch.Tensor] = (
        cast(Callable[..., torch.Tensor], torch.compile(raw_policy)) if args.compile else raw_policy
    )
    value_fn: Callable[..., torch.Tensor] = (
        cast(Callable[..., torch.Tensor], torch.compile(raw_value)) if args.compile else raw_value
    )
    proximal_fn: Callable[..., torch.Tensor] | None = (
        cast(Callable[..., torch.Tensor], torch.compile(proximal.model))
        if args.compile and proximal is not None
        else proximal.model
        if proximal is not None
        else None
    )

    saved_config = config_for_save(vars(args), runtime_keys=RUNTIME_KEYS)
    wandb_run = None
    started = time.perf_counter()

    def save_checkpoint() -> Path:
        return save_training_checkpoint(
            args.run_dir,
            model=raw_model,
            optimizer=optimizer,
            config=saved_config,
            progress=TrainingProgress(global_step=global_step, update=update),
            extras={
                "seed_cursor": seed_cursor.state_dict(),
                "master_weights": master.state_dict(),
                "proximal_policy_ewma": None if proximal is None else proximal.state_dict(),
                "reward_scaler": None if scaler is None else scaler.state_dict(),
                "entropy_controller": (
                    None if entropy_controller is None else entropy_controller.state_dict()
                ),
                "best_eval_score": best_eval_score,
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            },
        )

    env = make_env(args.num_envs, seed_cursor.allocate_block(args.num_envs), args.seed_stride)
    try:
        resolved_mask_key = _resolve_mask_key(env, mask_key)
        resolved_obs_keys = _resolve_obs_keys(env, raw_model, obs_keys, resolved_mask_key)

        extra_fields = {
            "actions": RolloutFieldSpec((), torch.int64, torch.device("cpu")),
            "logprobs": RolloutFieldSpec((), torch.float32, torch.device("cpu")),
            "values": RolloutFieldSpec((), torch.float32, torch.device("cpu")),
            "rewards": RolloutFieldSpec((), torch.float32, torch.device("cpu")),
            "dones": RolloutFieldSpec((), torch.float32, torch.device("cpu")),
            "scores": RolloutFieldSpec((), torch.int64, torch.device("cpu")),
        }
        buffer = RolloutBuffer.from_env_specs(
            args.rollout_steps,
            args.num_envs,
            env.observation_specs,
            extra_fields=extra_fields,
            device="cpu",
            mask_names=(resolved_mask_key,) if resolved_mask_key is not None else (),
        )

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

        obs = env.obs
        while global_step < args.total_steps:
            # --- Rollout collection ---
            buffer.reset()
            collection_start = time.perf_counter()
            for step in range(args.rollout_steps):
                obs_tensors = _obs_to_tensors(obs, resolved_obs_keys, device)
                mask_tensor = _mask_to_tensor(obs, resolved_mask_key, device)
                with torch.inference_mode(), _bf16_autocast(args, device):
                    logits = policy_fn(*obs_tensors)
                    values = value_fn(*obs_tensors)
                dist = Categorical(logits=_masked_logits(logits, mask_tensor))
                action = dist.sample()
                logprob = dist.log_prob(action)
                result = env.step(action.cpu().numpy())

                store_kwargs: dict[str, torch.Tensor] = {
                    key: tensor.cpu()
                    for key, tensor in zip(resolved_obs_keys, obs_tensors, strict=True)
                }
                for spec in env.observation_specs:
                    if spec.name not in store_kwargs and spec.name != resolved_mask_key:
                        store_kwargs[spec.name] = torch.from_numpy(obs[spec.name].copy())
                if resolved_mask_key is not None:
                    assert mask_tensor is not None
                    store_kwargs[resolved_mask_key] = mask_tensor.cpu()
                buffer.store(
                    step,
                    **store_kwargs,
                    actions=action.cpu(),
                    logprobs=logprob.float().cpu(),
                    values=values.float().cpu(),
                    rewards=torch.from_numpy(result.reward.copy()),
                    dones=torch.from_numpy(result.done.astype(np.float32)),
                    scores=torch.from_numpy(result.score.copy()),
                )
                obs = result.obs
                if result.done.any():
                    obs = env.reset_done(
                        result.done,
                        seed_cursor.allocate_block(args.num_envs),
                        seed_cursor.seed_stride,
                    )

            collection_seconds = time.perf_counter() - collection_start
            stored = buffer.as_dict()
            if resolved_mask_key is not None and resolved_mask_key != "masks":
                stored["masks"] = stored[resolved_mask_key]

            with torch.inference_mode(), _bf16_autocast(args, device):
                next_obs_tensors = _obs_to_tensors(obs, resolved_obs_keys, device)
                next_value = value_fn(*next_obs_tensors).float().cpu()

            rewards = stored["rewards"]
            scaled_rewards = scaler.scale(rewards) if scaler is not None else rewards
            advantages, returns = compute_gae(
                scaled_rewards,
                stored["values"],
                stored["dones"],
                next_value,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
            )
            rollout = stored | {
                "scaled_rewards": scaled_rewards,
                "advantages": advantages,
                "returns": returns,
            }

            # --- PPO Update ---
            current_entropy_coef = (
                entropy_controller.coef if entropy_controller is not None else args.entropy_coef
            )
            update_start = time.perf_counter()
            stats = _update_ppo(
                policy_fn=policy_fn,
                value_fn=value_fn,
                proximal_fn=proximal_fn,
                raw_model=raw_model,
                raw_policy=raw_policy,
                optimizer=optimizer,
                master=master,
                proximal=proximal,
                rollout=rollout,
                obs_keys=resolved_obs_keys,
                mask_key=resolved_mask_key,
                args=args,
                device=device,
                entropy_coef=current_entropy_coef,
            )
            update_seconds = time.perf_counter() - update_start

            entropy_update = (
                entropy_controller.update(
                    stats["normalized_entropy"],
                    progress=global_step / max(args.total_steps, 1),
                )
                if entropy_controller is not None
                and stats.get("normalized_entropy_valid_count", 0.0) > 0.0
                else None
            )

            global_step += args.num_envs * args.rollout_steps
            update += 1

            is_final = global_step >= args.total_steps
            is_eval = bool(args.eval_enabled) and (
                is_final or update % args.eval_interval_updates == 0
            )

            elapsed = max(time.perf_counter() - started, 1e-6)
            metrics = build_standard_ppo_metrics(
                update=update,
                global_step=global_step,
                elapsed=elapsed,
                rollout=rollout,
                update_stats=stats,
            )
            metrics |= {key: value for key, value in stats.items() if key.startswith("train/")}
            metrics["train/next_seed_start"] = seed_cursor.next_seed_start
            metrics["timing/collection_sec"] = collection_seconds
            metrics["timing/update_sec"] = update_seconds
            if proximal is not None:
                metrics["ppo/ewma_age"] = proximal.mean_age
            metrics |= entropy_metrics(
                stats, entropy_coef=current_entropy_coef, entropy_update=entropy_update
            )
            if extra_metrics_fn is not None:
                metrics |= extra_metrics_fn(rollout, args)

            eval_summary_text = ""
            eval_result: Any = None
            is_best = False
            if is_eval:
                eval_result = _evaluate_policy(
                    policy_fn=policy_fn,
                    make_env=make_env,
                    obs_keys=resolved_obs_keys,
                    mask_key=resolved_mask_key,
                    args=args,
                    device=device,
                )
                eval_metrics = build_evaluation_metrics(
                    eval_result, temperature=float(args.eval_temperature)
                )
                metrics |= eval_metrics
                eval_mean = float(eval_metrics["eval/score_mean"])
                objective = str(args.eval_objective).lower()
                is_best = _is_better_score(eval_mean, best_eval_score, objective)
                if is_best:
                    best_eval_score = eval_mean
                eval_summary_text = f" eval_mean={eval_mean:.2f}{'*' if is_best else ''}"

            checkpoint_path: Path | None = None
            if is_final or is_eval or update % args.checkpoint_interval_updates == 0:
                checkpoint_path = save_checkpoint()
            if is_eval:
                assert checkpoint_path is not None
                assert eval_result is not None
                append_evaluation_record(
                    args.run_dir,
                    global_step=global_step,
                    update=update,
                    checkpoint_path=checkpoint_path,
                    evaluation_config={
                        "seed_start": args.eval_seed_start,
                        "seed_num": args.eval_seed_num,
                        "seed_stride": args.eval_seed_stride,
                        "temperature": args.eval_temperature,
                    },
                    result=eval_result,
                )
                if is_best:
                    shutil.copy2(checkpoint_path, args.run_dir / BEST_CHECKPOINT_NAME)

            update_run_state(
                args.run_dir,
                global_step=global_step,
                update=update,
                wandb_run_id=None if wandb_run is None else wandb_run.id,
            )
            with (args.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(metrics) + "\n")
            if wandb_run is not None:
                wandb_run.log(metrics, step=global_step)

            ep_score = metrics.get("episode/score_mean")
            ep_text = f" ep_score={ep_score:.2f}" if isinstance(ep_score, (int, float)) else ""
            approx_kl = float(metrics.get("train/current_behavior_approx_kl", 0.0))
            print(
                f"upd={update} step={global_step} fps={metrics['summary/fps']:.0f} "
                f"rew={metrics['train/mean_reward']:.4f}{ep_text}{eval_summary_text} "
                f"ent={stats['entropy']:.3f} kl={approx_kl:.4f} "
                f"ev={metrics['train/explained_variance']:.3f}",
                flush=True,
            )
    finally:
        env.close()
        finish_wandb(wandb_run)
    return args.run_dir


def _update_ppo(
    *,
    policy_fn: Callable[..., torch.Tensor],
    value_fn: Callable[..., torch.Tensor],
    proximal_fn: Callable[..., torch.Tensor] | None,
    raw_model: nn.Module,
    raw_policy: nn.Module,
    optimizer: Any,
    master: FP32MasterWeights,
    proximal: PolicyEWMA | None,
    rollout: Mapping[str, torch.Tensor],
    obs_keys: Sequence[str],
    mask_key: str | None,
    args: argparse.Namespace,
    device: torch.device,
    entropy_coef: float,
) -> dict[str, float]:
    flat_obs = {key: rollout[key].flatten(0, 1).to(device) for key in obs_keys}
    flat_masks = (
        rollout[mask_key].flatten(0, 1).to(device=device, dtype=torch.bool)
        if mask_key is not None
        else None
    )
    actions = rollout["actions"].flatten().to(device)
    old_logprobs = rollout["logprobs"].flatten().to(device)
    advantages = rollout["advantages"].flatten().to(device)
    returns = rollout["returns"].flatten().to(device)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

    total_samples = actions.shape[0]
    totals: dict[str, float] = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": 0.0,
        "clip_frac": 0.0,
        "weighted_policy_loss": 0.0,
        "weighted_value_loss": 0.0,
        "entropy_loss": 0.0,
        "total_loss": 0.0,
    }
    policy_metrics = PolicyUpdateMetrics(args.clip)
    norm_entropy_acc = NormalizedEntropyAccumulator()
    policy_steps = 0
    value_steps = 0
    trust_region_stops = 0
    grad_norm = 0.0
    last_kl = 0.0
    stop_actor = False

    use_normalized_entropy = bool(args.normalized_entropy or args.entropy_target_start is not None)
    max_abs_log_ratio = float(args.max_abs_log_ratio) if args.max_abs_log_ratio else None
    target_kl = float(args.target_kl) if args.target_kl else None

    for _ in range(args.epochs):
        permutation = torch.randperm(total_samples, device=device)
        for start in range(0, total_samples, args.minibatch_size):
            idx = permutation[start : start + args.minibatch_size]
            mb_obs = tuple(flat_obs[key][idx] for key in obs_keys)
            mb_masks = None if flat_masks is None else flat_masks[idx]
            mb_returns = returns[idx]

            actor_loss: torch.Tensor | None = None
            policy_loss_val = 0.0
            entropy_val = 0.0
            entropy_loss_val = 0.0
            clip_frac_val = 0.0

            with _bf16_autocast(args, device):
                value_pred = value_fn(*mb_obs)
                logits = policy_fn(*mb_obs) if not stop_actor else None
                proximal_logits = None
                if not stop_actor and proximal_fn is not None:
                    with torch.inference_mode():
                        proximal_logits = proximal_fn(*mb_obs)

            if logits is not None:
                dist = Categorical(logits=_masked_logits(logits, mb_masks))
                new_logprob = dist.log_prob(actions[idx])
                proximal_logprob = None
                if proximal_logits is not None:
                    proximal_dist = Categorical(logits=_masked_logits(proximal_logits, mb_masks))
                    proximal_logprob = proximal_dist.log_prob(actions[idx])
                surrogate = policy_surrogate(
                    new_logprob=new_logprob,
                    behavior_logprob=old_logprobs[idx],
                    advantages=advantages[idx],
                    clip=args.clip,
                    proximal_logprob=proximal_logprob,
                    max_abs_log_ratio=max_abs_log_ratio,
                    target_kl=target_kl,
                )
                policy_metrics.add(surrogate, new_logprob, old_logprobs[idx], proximal_logprob)
                if surrogate.current_behavior_approx_kl is not None:
                    last_kl = float(surrogate.current_behavior_approx_kl.item())
                if (
                    surrogate.stop_reason is not None
                    or surrogate.loss is None
                    or surrogate.clipping_ratio is None
                ):
                    stop_actor = True
                    trust_region_stops += 1
                else:
                    raw_entropy = dist.entropy()
                    entropy = raw_entropy.mean()
                    if mb_masks is not None:
                        norm_entropy = norm_entropy_acc.add(raw_entropy, mb_masks)
                    else:
                        full_mask = torch.ones_like(logits, dtype=torch.bool)
                        norm_entropy = norm_entropy_acc.add(raw_entropy, full_mask)
                    entropy_term = norm_entropy if use_normalized_entropy else entropy
                    actor_loss = surrogate.loss - entropy_coef * entropy_term
                    policy_loss_val = float(surrogate.loss.item())
                    entropy_val = float(entropy.item())
                    entropy_loss_val = float((-entropy_coef * entropy_term).item())
                    clip_frac_val = float(
                        (surrogate.clipping_ratio.sub(1.0).abs() > args.clip).float().mean().item()
                    )

            value_loss = 0.5 * (value_pred.float() - mb_returns).square().mean()
            loss = args.value_coef * value_loss
            if actor_loss is not None:
                loss = loss + actor_loss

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
            if actor_loss is not None:
                policy_steps += 1
                if proximal is not None:
                    proximal.update(raw_policy)
                totals["policy_loss"] += policy_loss_val
                totals["weighted_policy_loss"] += policy_loss_val
                totals["entropy"] += entropy_val
                totals["entropy_loss"] += entropy_loss_val
                totals["clip_frac"] += clip_frac_val
            value_steps += 1
            totals["value_loss"] += float(value_loss.item())
            totals["weighted_value_loss"] += float(args.value_coef * value_loss.item())
            totals["total_loss"] += float(loss.item())

    p_denom = max(policy_steps, 1)
    v_denom = max(value_steps, 1)
    summary: dict[str, float] = {
        "policy_loss": totals["policy_loss"] / p_denom,
        "weighted_policy_loss": totals["weighted_policy_loss"] / p_denom,
        "entropy": totals["entropy"] / p_denom,
        "entropy_loss": totals["entropy_loss"] / p_denom,
        "clip_frac": totals["clip_frac"] / p_denom,
        "value_loss": totals["value_loss"] / v_denom,
        "weighted_value_loss": totals["weighted_value_loss"] / v_denom,
        "total_loss": totals["total_loss"] / v_denom,
        "grad_norm": grad_norm,
        "current_behavior_approx_kl": last_kl,
        "trust_region_stop_count": float(trust_region_stops),
    }
    return (
        summary | norm_entropy_acc.stats() | policy_metrics.metrics() | optimizer_metrics(optimizer)
    )


def _evaluate_policy(
    *,
    policy_fn: Callable[..., torch.Tensor],
    make_env: Callable[[int, int, int], Any],
    obs_keys: Sequence[str],
    mask_key: str | None,
    args: argparse.Namespace,
    device: torch.device,
) -> Any:
    temperature = float(args.eval_temperature)

    def select_actions(
        obs: dict[str, np.ndarray], active: np.ndarray, _seeds: np.ndarray
    ) -> np.ndarray:
        obs_tensors = _obs_to_tensors(obs, obs_keys, device)
        mask_tensor = _mask_to_tensor(obs, mask_key, device)
        with torch.inference_mode(), _bf16_autocast(args, device):
            logits = policy_fn(*obs_tensors)
        masked = _masked_logits(logits, mask_tensor)
        if temperature == 0.0:
            actions = masked.argmax(dim=-1)
        else:
            actions = Categorical(logits=masked / temperature).sample()
        result = actions.cpu().numpy()
        return np.where(active, result, 0)

    return evaluate_fixed_seeds(
        make_env=make_env,
        action_selector=select_actions,
        seed_start=int(args.eval_seed_start),
        seed_num=int(args.eval_seed_num),
        seed_stride=int(args.eval_seed_stride),
        num_envs=int(args.eval_num_envs),
    )
