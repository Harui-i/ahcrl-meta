"""PPO trainer for AHC061 RoPE token models using the shared Rust vector-environment protocol."""

import argparse
import json
import math
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from ahcrl.envs import RustVecEnv, cargo_server_command
from ahcrl.training import (
    ENTROPY_CONFIG_DEFAULTS,
    ENTROPY_FLOAT_OPTIONAL_KEYS,
    ENTROPY_RESUME_OVERRIDE_KEYS,
    FixedSeedEvaluation,
    FP32MasterWeights,
    HybridModularOptimizer,
    NormalizedEntropyAccumulator,
    OptimizerLike,
    RolloutBuffer,
    RolloutFieldSpec,
    TrainingProgress,
    TrainingSeedCursor,
    WandbConfig,
    append_evaluation_record,
    build_entropy_controller,
    build_evaluation_metrics,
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
from ahcrl.training.config import load_toml_config
from ahcrl.training.ppo import policy_surrogate, tensor_range

from .encoder import (
    CATEGORICAL_EXCLUDED_CHANNELS,
    MAX_LEVEL,
    MAX_PLAYERS,
    NUM_PLANES,
    reconstruct_planes,
    split_planes,
)
from .model import PPOModel, RunningObservationNormalizer

ROOT = Path(__file__).resolve().parents[4]
RL_TOOLS_MANIFEST = ROOT / "contests" / "ahc-061" / "rl-tools" / "Cargo.toml"
MODEL_DTYPE = torch.bfloat16

EPISODE_STEPS = 100
DEFAULT_CONFIG: dict[str, Any] = {
    "num_envs": 1024,
    "env_workers": 0,
    "total_steps": 200_000_000,
    "rollout_steps": 100,
    "seed_start": 10_000,
    "seed_stride": 1,
    "seed_group_size": 4,
    "grpo_weight": 0.2,
    "fixed_m": None,
    "fixed_u": None,
    "pf_particles": 64,
    "device": "auto",
    "compile": True,
    "lr": 0.00088296365,
    "lr_decay_start_step": None,
    "lr_power_t0": 150_000_000,
    "lr_power_exponent": 0.7,
    "lr_min_ratio": 0.025,
    "optimizer": "modula",
    "weight_decay": 0.0,
    "modula_momentum": 0.95,
    "modula_nesterov": True,
    "modula_diagnostics_interval": 100,
    "modula_initialize": True,
    "modula_project": False,
    "modula_target_kl": 0.03,
    "gamma": 1.0,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "epochs": 1,
    "minibatch_size": 1024,
    "entropy_coef": 0.00005,
    **ENTROPY_CONFIG_DEFAULTS,
    "value_coef": 0.5,
    "max_grad_norm": 0.5,
    "reward_scale": True,
    "per_step_adv_norm": True,
    "adv_norm_floor": 0.02,
    "obs_norm": True,
    "obs_norm_epsilon": 1e-8,
    "artifact_dir": ROOT / "contests/ahc-061/artifacts/ppo",
    "checkpoint_interval_updates": 40,
    "eval_enabled": True,
    "eval_interval_updates": None,
    "eval_seed_start": 0,
    "eval_seed_num": 512,
    "eval_seed_stride": 1,
    "eval_temperature": 0.0,
    "eval_pf_particles": None,
    "model_channels": 64,
    "model_blocks": 4,
    "model_token_heads": 2,
    "wandb_enabled": False,
    "wandb_project": "ahcrl-meta-ahc061",
    "wandb_entity": None,
    "wandb_name": None,
    "wandb_mode": "online",
    "wandb_tags": [],
}
RUNTIME_KEYS = {"run_dir", "resume_dir", "stop_after_steps"}
RESUME_ALLOWED_OVERRIDE_KEYS = {
    "total_steps",
    "epochs",
    "lr",
    "lr_decay_start_step",
    "lr_power_t0",
    "lr_power_exponent",
    "lr_min_ratio",
    "grpo_weight",
    "entropy_coef",
    *ENTROPY_RESUME_OVERRIDE_KEYS,
    "num_envs",
    "env_workers",
    "eval_enabled",
    "eval_interval_updates",
    "eval_seed_start",
    "eval_seed_num",
    "eval_seed_stride",
    "eval_temperature",
    "eval_pf_particles",
    "pf_particles",
    "wandb_name",
    "wandb_enabled",
    "wandb_tags",
}
WANDB_CONFIG_KEYS = {
    "wandb_enabled",
    "wandb_project",
    "wandb_entity",
    "wandb_name",
    "wandb_mode",
    "wandb_tags",
}
_LEGACY_INERT_CONFIG_KEYS = frozenset(
    {
        "proximal_ewma",
        "proximal_ewma_com",
        "lr_schedule",
        "lr_warmup",
        "lr_warmup_fraction",
        "lr_decay_fraction",
        "lr_resume_warmup_steps",
        "lr_resume_warmup_start_step",
        "lr_resume_warmup_start_lr",
        "grpo_mode",
        "per_mu_reward_scale",
        "entropy_coef_end",
        "entropy_schedule_start_fraction",
        "distill_teacher_checkpoint",
        "distill_coef",
        "distill_decay_steps",
        "distill_decay_start_steps",
        "distill_schedule_floor",
        "distill_teacher_steps",
        "distill_stop_after_teacher",
        "distill_epochs",
        "distill_value_coef",
        "distill_value_follow_policy_schedule",
        "model_critic_channels",
        "model_kernel_size",
        "model_global_context",
        "model_grid_attention",
    }
)


def _load_migrated_saved_config(run_dir: Path) -> dict[str, Any]:
    """Load saved config.json, migrating compatible pre-refactor RoPE configs."""
    path = run_dir / "config.json"
    if not path.exists():
        raise FileNotFoundError(f"saved config not found: {path}")
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"saved config must be an object: {path}")
    migrated = _migrate_legacy_saved_config(raw)
    unknown = sorted(set(migrated) - set(DEFAULT_CONFIG))
    if unknown:
        raise ValueError(f"unknown saved config keys: {', '.join(unknown)}")
    return migrated


def _migrate_legacy_saved_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    is_legacy = bool(set(raw) & _LEGACY_INERT_CONFIG_KEYS)
    if raw.get("proximal_ewma"):
        raise ValueError("cannot resume legacy run with proximal_ewma enabled")
    lr_schedule = raw.get("lr_schedule", "cosine" if is_legacy else "power")
    if lr_schedule != "power":
        raise ValueError(f"cannot resume legacy run with lr_schedule={lr_schedule!r}")
    if raw.get("lr_warmup"):
        raise ValueError("cannot resume legacy run with lr_warmup enabled")
    if int(raw.get("lr_resume_warmup_steps") or 0) > 0:
        raise ValueError("cannot resume legacy run with lr_resume_warmup_steps > 0")
    per_mu = raw.get("per_mu_reward_scale", False if is_legacy else True)
    if raw.get("reward_scale", True) and per_mu is False:
        raise ValueError("cannot resume legacy run with scalar reward scaling")
    grpo_mode = raw.get("grpo_mode", "std" if is_legacy else "max_rel")
    if (
        grpo_mode != "max_rel"
        and float(raw.get("grpo_weight", 0.0)) > 0.0
        and int(raw.get("seed_group_size", 1)) > 1
    ):
        raise ValueError(f"cannot resume legacy run with grpo_mode={grpo_mode!r}")
    if raw.get("entropy_coef_end") is not None:
        raise ValueError("cannot resume legacy run with linear entropy_coef_end schedule")
    if float(raw.get("entropy_schedule_start_fraction") or 0.0) > 0.0:
        raise ValueError("cannot resume legacy run with entropy_schedule_start_fraction > 0")
    if (
        raw.get("distill_teacher_checkpoint") is not None
        or float(raw.get("distill_coef") or 0.0) > 0.0
        or float(raw.get("distill_value_coef") or 0.0) > 0.0
        or int(raw.get("distill_teacher_steps") or 0) > 0
    ):
        raise ValueError("cannot resume legacy run with distillation enabled")
    if int(raw.get("model_token_heads", 0) or 0) <= 0:
        raise ValueError("cannot resume legacy non-token (ConvNeXt) run")
    critic_channels = int(raw.get("model_critic_channels") or 0)
    if critic_channels not in (0, int(raw.get("model_channels", DEFAULT_CONFIG["model_channels"]))):
        raise ValueError(f"cannot resume legacy run with model_critic_channels={critic_channels}")
    return {key: value for key, value in raw.items() if key not in _LEGACY_INERT_CONFIG_KEYS}


class PerMURewardScaler:
    """Maintain independent running reward std scalers per (U, M) bucket."""

    NUM_U = MAX_LEVEL
    NUM_M = MAX_PLAYERS - 1
    NUM_BUCKETS = NUM_U * NUM_M

    def __init__(self, epsilon: float = 1e-8) -> None:
        self.epsilon = epsilon
        self.count = [0] * self.NUM_BUCKETS
        self.mean = [0.0] * self.NUM_BUCKETS
        self.m2 = [0.0] * self.NUM_BUCKETS

    def scale(self, rewards: torch.Tensor, bucket_ids: torch.Tensor) -> torch.Tensor:
        flat_r = rewards.detach().float().flatten()
        flat_b = bucket_ids.detach().long().flatten()
        stds = torch.empty(self.NUM_BUCKETS, dtype=torch.float32)
        for bucket in range(self.NUM_BUCKETS):
            mask = flat_b == bucket
            if bool(mask.any()):
                values = flat_r[mask]
                batch_count = int(values.numel())
                batch_mean = float(values.mean())
                batch_m2 = float((values - batch_mean).square().sum())
                if self.count[bucket] == 0:
                    self.count[bucket] = batch_count
                    self.mean[bucket] = batch_mean
                    self.m2[bucket] = batch_m2
                else:
                    total = self.count[bucket] + batch_count
                    delta = batch_mean - self.mean[bucket]
                    self.mean[bucket] += delta * batch_count / total
                    self.m2[bucket] += (
                        batch_m2 + delta * delta * self.count[bucket] * batch_count / total
                    )
                    self.count[bucket] = total
            stds[bucket] = max((self.m2[bucket] / max(self.count[bucket], 1)) ** 0.5, self.epsilon)
        return rewards / stds[bucket_ids.long()].to(device=rewards.device, dtype=rewards.dtype)

    def state_dict(self) -> dict[str, Any]:
        return {
            "per_mu": True,
            "epsilon": self.epsilon,
            "count": list(self.count),
            "mean": list(self.mean),
            "m2": list(self.m2),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not state.get("per_mu"):
            raise ValueError("cannot load scalar reward_scaler state into PerMURewardScaler")
        count = [int(v) for v in state["count"]]
        mean = [float(v) for v in state["mean"]]
        m2 = [float(v) for v in state["m2"]]
        if not (len(count) == len(mean) == len(m2) == self.NUM_BUCKETS):
            raise ValueError(f"per-MU reward_scaler state must have {self.NUM_BUCKETS} buckets")
        self.epsilon = float(state["epsilon"])
        self.count = count
        self.mean = mean
        self.m2 = m2


def _extract_mu_bucket(obs: dict[str, np.ndarray]) -> torch.Tensor:
    m_norm = torch.from_numpy(obs["scalars"][:, 1]).float()
    u_norm = torch.from_numpy(obs["scalars"][:, 2]).float()
    m_idx = (m_norm * MAX_PLAYERS).round().long().clamp(2, MAX_PLAYERS) - 2
    u_idx = (u_norm * MAX_LEVEL).round().long().clamp(1, MAX_LEVEL) - 1
    return u_idx * (MAX_PLAYERS - 1) + m_idx


def create_model(args: argparse.Namespace, device: torch.device) -> PPOModel:
    model = PPOModel(
        channels=args.model_channels,
        blocks=args.model_blocks,
        token_heads=getattr(args, "model_token_heads", 2),
    ).to(device=device)
    if device.type == "cuda":
        model = model.to(dtype=MODEL_DTYPE)
    if args.obs_norm:
        model.observation_normalizer = RunningObservationNormalizer(
            NUM_PLANES,
            args.obs_norm_epsilon,
            excluded_channels=CATEGORICAL_EXCLUDED_CHANNELS,
        ).to(device=device)
    return model


def _model_forward(
    model: nn.Module,
    observations: torch.Tensor,
    critic_features: torch.Tensor,
    action_features: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if action_features is None:
        return model(observations, critic_features, False)  # type: ignore[call-arg]
    return model(observations, critic_features, False, action_features)  # type: ignore[call-arg]


def _model_policy_logits(
    model: nn.Module,
    observations: torch.Tensor,
    action_features: torch.Tensor | None = None,
) -> torch.Tensor:
    if hasattr(model, "policy_logits"):
        if action_features is None:
            return model.policy_logits(observations, False)  # type: ignore[attr-defined, call-arg]
        return model.policy_logits(observations, False, action_features)  # type: ignore[attr-defined, call-arg]
    if action_features is None:
        return model(observations)  # type: ignore[call-arg]
    return model(observations, action_features)  # type: ignore[call-arg]


def _model_value(
    model: nn.Module, observations: torch.Tensor, critic_features: torch.Tensor
) -> torch.Tensor:
    if hasattr(model, "value_predictions"):
        return model.value_predictions(observations, critic_features, False)  # type: ignore[attr-defined, call-arg]
    return model(observations, critic_features).squeeze(-1)  # type: ignore[call-arg]


def _observation_normalizer(model: nn.Module) -> RunningObservationNormalizer | None:
    original = getattr(model, "_orig_mod", model)
    normalizer = getattr(original, "observation_normalizer", None)
    return normalizer if isinstance(normalizer, RunningObservationNormalizer) else None


def _to_model_tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    tensor = torch.from_numpy(array).to(device=device)
    if device.type == "cpu":
        tensor = tensor.clone()
    return tensor.to(dtype=MODEL_DTYPE if device.type == "cuda" else torch.float32)


def _obs_to_planes(obs: dict[str, np.ndarray], device: torch.device) -> torch.Tensor:
    return reconstruct_planes(
        _to_model_tensor(obs["spatial_planes"], device),
        _to_model_tensor(obs["scalars"], device),
    )


def _batched_value_predictions(
    value_model: nn.Module,
    obs_spatial: torch.Tensor,
    obs_scalars: torch.Tensor,
    critic_features: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    *,
    static_coords: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Evaluate the independent critic after actor-only rollout collection."""
    rollout_steps, num_envs = obs_spatial.shape[:2]
    flat_spatial = obs_spatial.flatten(0, 1).to(device)
    flat_scalars = obs_scalars.flatten(0, 1).to(device)
    flat_critic_features = critic_features.flatten(0, 1).to(device)
    total_items = flat_spatial.shape[0]
    batch_size = min(max(int(args.minibatch_size) * 4, 4096), total_items)
    values: list[torch.Tensor] = []
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, total_items, batch_size):
            index = slice(start, start + batch_size)
            chunk_obs = reconstruct_planes(
                flat_spatial[index], flat_scalars[index], static_coords=static_coords
            )
            values.append(_model_value(value_model, chunk_obs, flat_critic_features[index]))
        stacked = torch.cat(values).float()
        if not bool(torch.isfinite(stacked).all().item()):
            raise FloatingPointError("non-finite critic output after rollout")
    elapsed = time.perf_counter() - started
    return stacked.cpu().reshape(rollout_steps, num_envs), elapsed


def _make_rollout_buffer(
    args: argparse.Namespace, device: torch.device, obs: dict[str, np.ndarray]
) -> RolloutBuffer:
    model_device = device if device.type == "cuda" else torch.device("cpu")
    model_dtype = MODEL_DTYPE if device.type == "cuda" else torch.float32
    fields: dict[str, RolloutFieldSpec] = {
        "obs_spatial": RolloutFieldSpec(
            tuple(obs["spatial_planes"].shape[1:]), model_dtype, model_device
        ),
        "obs_scalars": RolloutFieldSpec(tuple(obs["scalars"].shape[1:]), model_dtype, model_device),
        "action_features": RolloutFieldSpec(
            tuple(obs["action_features"].shape[1:]), model_dtype, model_device
        ),
        "critic_features": RolloutFieldSpec(
            tuple(obs["critic_oracle"].shape[1:]), model_dtype, model_device
        ),
        "actions": RolloutFieldSpec((), torch.int64, model_device),
        "logprobs": RolloutFieldSpec((), torch.float32, model_device),
        "rewards": RolloutFieldSpec((), torch.float32, torch.device("cpu")),
        "dones": RolloutFieldSpec((), torch.float32, torch.device("cpu")),
        "scores": RolloutFieldSpec((), torch.int64, torch.device("cpu")),
        "masks": RolloutFieldSpec(tuple(obs["mask"].shape[1:]), torch.bool, model_device),
    }
    if args.reward_scale:
        fields["mu_bucket"] = RolloutFieldSpec((), torch.int64, torch.device("cpu"))
    return RolloutBuffer(args.rollout_steps, args.num_envs, fields)


def _finalize_rollout(
    stored: dict[str, torch.Tensor],
    static_coords: torch.Tensor | None,
    next_encoded: torch.Tensor,
    next_oracle: torch.Tensor,
    critic: nn.Module,
    args: argparse.Namespace,
    device: torch.device,
    reward_scaler: PerMURewardScaler | None,
    forward_seconds: float,
    env_step_seconds: float,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    critic_forward_seconds = 0.0
    with torch.inference_mode():
        started = time.perf_counter()
        next_value = _model_value(critic, next_encoded, next_oracle).float().cpu()
        critic_forward_seconds += time.perf_counter() - started
    stored["values"], elapsed = _batched_value_predictions(
        critic,
        stored["obs_spatial"],
        stored["obs_scalars"],
        stored["critic_features"],
        args,
        device,
        static_coords=static_coords,
    )
    if static_coords is not None:
        stored["static_coords"] = static_coords
    critic_forward_seconds += elapsed
    raw_rewards = stored["rewards"]
    scaled_rewards = (
        reward_scaler.scale(raw_rewards, stored["mu_bucket"])
        if reward_scaler is not None
        else raw_rewards
    )
    stacked_dones = stored["dones"]
    stacked_values = stored["values"]
    advantages = torch.zeros_like(scaled_rewards)
    last_gae = torch.zeros(args.num_envs)
    for step in reversed(range(args.rollout_steps)):
        next_value_step = next_value if step == args.rollout_steps - 1 else stacked_values[step + 1]
        nonterminal = 1.0 - stacked_dones[step]
        delta = (
            scaled_rewards[step] + args.gamma * next_value_step * nonterminal - stacked_values[step]
        )
        last_gae = delta + args.gamma * args.gae_lambda * nonterminal * last_gae
        advantages[step] = last_gae
    return (
        {
            **stored,
            "rewards": raw_rewards,
            "scaled_rewards": scaled_rewards,
            "dones": stacked_dones,
            "values": stacked_values,
            "advantages": advantages,
            "returns": advantages + stacked_values,
        },
        {
            "forward_seconds": forward_seconds,
            "critic_forward_seconds": critic_forward_seconds,
            "env_step_seconds": env_step_seconds,
        },
    )


def collect_rollout(
    model: nn.Module,
    env: RustVecEnv,
    obs: dict[str, np.ndarray],
    seed_cursor: TrainingSeedCursor,
    args: argparse.Namespace,
    device: torch.device,
    reward_scaler: PerMURewardScaler | None,
    rollout_buffer: RolloutBuffer | None = None,
    *,
    policy_model: nn.Module | None = None,
    value_model: nn.Module | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, np.ndarray], dict[str, float]]:
    if rollout_buffer is None:
        rollout_buffer = _make_rollout_buffer(args, device, obs)
    rollout_buffer.reset()
    actor = model if policy_model is None else policy_model
    critic = model if value_model is None else value_model
    normalizer = _observation_normalizer(model)
    forward_seconds = 0.0
    env_step_seconds = 0.0
    all_logits_finite = torch.tensor(True, device=device)
    last_static_coords: torch.Tensor | None = None
    for step in range(args.rollout_steps):
        mu_bucket = _extract_mu_bucket(obs) if args.reward_scale else None
        encoded = _obs_to_planes(obs, device)
        oracle = _to_model_tensor(obs["critic_oracle"], device)
        if normalizer is not None:
            encoded = normalizer.update_and_normalize(encoded)
        action_features = _to_model_tensor(obs["action_features"], device)
        mask = torch.from_numpy(obs["mask"]).to(device=device)
        if device.type == "cpu":
            mask = mask.clone()
        started = time.perf_counter()
        with torch.inference_mode():
            logits = _model_policy_logits(actor, encoded, action_features)
            all_logits_finite = all_logits_finite & torch.isfinite(logits).all()
            dist = Categorical(logits=logits.float().masked_fill(~mask, -1e9))
            action = dist.sample()
            logprob = dist.log_prob(action)
        action_cpu = action.cpu().numpy()
        forward_seconds += time.perf_counter() - started
        started = time.perf_counter()
        result = env.step(action_cpu)
        env_step_seconds += time.perf_counter() - started
        spatial, scalars, last_static_coords = split_planes(encoded)
        obs_fields: dict[str, torch.Tensor] = {
            "obs_spatial": spatial,
            "obs_scalars": scalars,
            "action_features": action_features,
        }
        if mu_bucket is not None:
            obs_fields["mu_bucket"] = mu_bucket
        rollout_buffer.store(
            step,
            **obs_fields,
            critic_features=oracle,
            actions=action,
            logprobs=logprob.float(),
            rewards=torch.from_numpy(result.reward.copy()),
            dones=torch.from_numpy(result.done.astype(np.float32)),
            scores=torch.from_numpy(result.score.copy()),
            masks=mask,
        )
        obs = result.obs
        if result.done.any():
            obs = env.reset_done(
                result.done, seed_cursor.allocate_block(args.num_envs), seed_cursor.seed_stride
            )

    if not bool(all_logits_finite.item()):
        raise FloatingPointError("non-finite actor output during rollout")

    next_encoded = _obs_to_planes(obs, device)
    next_oracle = _to_model_tensor(obs["critic_oracle"], device)
    if normalizer is not None:
        next_encoded = normalizer.normalize(next_encoded)
    rollout, timing = _finalize_rollout(
        rollout_buffer.as_dict(),
        last_static_coords,
        next_encoded,
        next_oracle,
        critic,
        args,
        device,
        reward_scaler,
        forward_seconds,
        env_step_seconds,
    )
    return rollout, obs, timing


def collect_rollout_double_buffered(
    model: nn.Module,
    envs: tuple[RustVecEnv, RustVecEnv],
    obs_pair: tuple[dict[str, np.ndarray], dict[str, np.ndarray]],
    seed_cursor: TrainingSeedCursor,
    args: argparse.Namespace,
    device: torch.device,
    reward_scaler: PerMURewardScaler | None,
    rollout_buffer: RolloutBuffer,
    *,
    policy_model: nn.Module | None = None,
    value_model: nn.Module | None = None,
) -> tuple[
    dict[str, torch.Tensor],
    tuple[dict[str, np.ndarray], dict[str, np.ndarray]],
    dict[str, float],
]:
    """Overlap Rust environment stepping on half A with GPU policy inference on half B."""
    env_a, env_b = envs
    obs_a, obs_b = obs_pair
    half = env_a.num_envs
    rollout_buffer.reset()
    actor = model if policy_model is None else policy_model
    critic = model if value_model is None else value_model
    normalizer = _observation_normalizer(model)
    forward_seconds = 0.0
    env_step_seconds = 0.0
    all_logits_finite = torch.tensor(True, device=device)
    last_static_coords: torch.Tensor | None = None
    for step in range(args.rollout_steps):
        mu_bucket_a = _extract_mu_bucket(obs_a) if args.reward_scale else None
        encoded_a = _obs_to_planes(obs_a, device)
        oracle_a = _to_model_tensor(obs_a["critic_oracle"], device)
        if normalizer is not None:
            encoded_a = normalizer.update_and_normalize(encoded_a)
        action_features_a = _to_model_tensor(obs_a["action_features"], device)
        mask_a = torch.from_numpy(obs_a["mask"]).to(device=device)
        if device.type == "cpu":
            mask_a = mask_a.clone()
        started = time.perf_counter()
        with torch.inference_mode():
            logits_a = _model_policy_logits(actor, encoded_a, action_features_a)
            all_logits_finite = all_logits_finite & torch.isfinite(logits_a).all()
            dist_a = Categorical(logits=logits_a.float().masked_fill(~mask_a, -1e9))
            action_a = dist_a.sample()
            logprob_a = dist_a.log_prob(action_a)
        action_a_cpu = action_a.cpu().numpy()
        forward_seconds += time.perf_counter() - started
        env_a.step_async(action_a_cpu)

        mu_bucket_b = _extract_mu_bucket(obs_b) if args.reward_scale else None
        encoded_b = _obs_to_planes(obs_b, device)
        oracle_b = _to_model_tensor(obs_b["critic_oracle"], device)
        if normalizer is not None:
            encoded_b = normalizer.update_and_normalize(encoded_b)
        action_features_b = _to_model_tensor(obs_b["action_features"], device)
        mask_b = torch.from_numpy(obs_b["mask"]).to(device=device)
        if device.type == "cpu":
            mask_b = mask_b.clone()
        started = time.perf_counter()
        with torch.inference_mode():
            logits_b = _model_policy_logits(actor, encoded_b, action_features_b)
            all_logits_finite = all_logits_finite & torch.isfinite(logits_b).all()
            dist_b = Categorical(logits=logits_b.float().masked_fill(~mask_b, -1e9))
            action_b = dist_b.sample()
            logprob_b = dist_b.log_prob(action_b)
        action_b_cpu = action_b.cpu().numpy()
        forward_seconds += time.perf_counter() - started
        env_b.step_async(action_b_cpu)

        started = time.perf_counter()
        res_a = env_a.step_wait()
        reset_a = bool(res_a.done.any())
        if reset_a:
            env_a.reset_done_async(
                res_a.done, seed_cursor.allocate_block(half), seed_cursor.seed_stride
            )
        res_b = env_b.step_wait()
        reset_b = bool(res_b.done.any())
        if reset_b:
            env_b.reset_done_async(
                res_b.done, seed_cursor.allocate_block(half), seed_cursor.seed_stride
            )
        env_step_seconds += time.perf_counter() - started

        spatial_a, scalars_a, _ = split_planes(encoded_a)
        spatial_b, scalars_b, last_static_coords = split_planes(encoded_b)
        obs_fields: dict[str, torch.Tensor] = {
            "obs_spatial": torch.cat((spatial_a, spatial_b), dim=0),
            "obs_scalars": torch.cat((scalars_a, scalars_b), dim=0),
            "action_features": torch.cat((action_features_a, action_features_b), dim=0),
        }
        if mu_bucket_a is not None and mu_bucket_b is not None:
            obs_fields["mu_bucket"] = torch.cat((mu_bucket_a, mu_bucket_b), dim=0)
        rollout_buffer.store(
            step,
            **obs_fields,
            critic_features=torch.cat((oracle_a, oracle_b), dim=0),
            actions=torch.cat((action_a, action_b), dim=0),
            logprobs=torch.cat((logprob_a.float(), logprob_b.float()), dim=0),
            rewards=torch.from_numpy(np.concatenate((res_a.reward, res_b.reward))),
            dones=torch.from_numpy(np.concatenate((res_a.done, res_b.done)).astype(np.float32)),
            scores=torch.from_numpy(np.concatenate((res_a.score, res_b.score))),
            masks=torch.cat((mask_a, mask_b), dim=0),
        )
        started = time.perf_counter()
        obs_a = env_a.reset_done_wait() if reset_a else res_a.obs
        obs_b = env_b.reset_done_wait() if reset_b else res_b.obs
        env_step_seconds += time.perf_counter() - started

    if not bool(all_logits_finite.item()):
        raise FloatingPointError("non-finite actor output during rollout")

    next_encoded = torch.cat((_obs_to_planes(obs_a, device), _obs_to_planes(obs_b, device)), dim=0)
    next_oracle = torch.cat(
        (
            _to_model_tensor(obs_a["critic_oracle"], device),
            _to_model_tensor(obs_b["critic_oracle"], device),
        ),
        dim=0,
    )
    if normalizer is not None:
        next_encoded = normalizer.normalize(next_encoded)
    rollout, timing = _finalize_rollout(
        rollout_buffer.as_dict(),
        last_static_coords,
        next_encoded,
        next_oracle,
        critic,
        args,
        device,
        reward_scaler,
        forward_seconds,
        env_step_seconds,
    )
    return rollout, (obs_a, obs_b), timing


def _select_eval_actions(
    logits: torch.Tensor,
    mask: torch.Tensor,
    *,
    temperature: float,
    generator: torch.Generator | None,
) -> np.ndarray:
    masked_logits = logits.float().masked_fill(~mask, -1e9)
    if temperature <= 0.0:
        actions = masked_logits.argmax(dim=-1)
    else:
        probs = torch.softmax(masked_logits / temperature, dim=-1)
        actions = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
    return actions.cpu().numpy()


def run_fixed_seed_evaluation(
    model: nn.Module,
    raw_model: PPOModel,
    eval_envs: RustVecEnv | tuple[RustVecEnv, RustVecEnv],
    args: argparse.Namespace,
    device: torch.device,
    *,
    policy_model: nn.Module | None = None,
) -> FixedSeedEvaluation:
    """Fast fixed-seed evaluation reusing persistent RustVecEnv(s) and compiled policy."""
    started = time.perf_counter()
    actor = model if policy_model is None else policy_model
    normalizer = _observation_normalizer(model)
    temperature = float(args.eval_temperature)
    generator = (
        torch.Generator(device=device).manual_seed(int(args.eval_seed_start))
        if temperature > 0.0
        else None
    )
    was_training = raw_model.training
    raw_model.eval()
    try:
        if isinstance(eval_envs, tuple):
            env_a, env_b = eval_envs
            half = env_a.num_envs
            seed_a = int(args.eval_seed_start)
            seed_b = seed_a + half * int(args.eval_seed_stride)
            obs_a = env_a.reset(seed_a, int(args.eval_seed_stride))
            obs_b = env_b.reset(seed_b, int(args.eval_seed_stride))
            scores_a = np.zeros(half, dtype=np.int64)
            scores_b = np.zeros(half, dtype=np.int64)
            with torch.inference_mode():
                for _ in range(EPISODE_STEPS):
                    planes_a = _obs_to_planes(obs_a, device)
                    if normalizer is not None:
                        planes_a = normalizer.normalize(planes_a)
                    af_a = _to_model_tensor(obs_a["action_features"], device)
                    mask_a = torch.from_numpy(obs_a["mask"]).to(device=device)
                    logits_a = _model_policy_logits(actor, planes_a, af_a)
                    env_a.step_async(
                        _select_eval_actions(
                            logits_a, mask_a, temperature=temperature, generator=generator
                        )
                    )

                    planes_b = _obs_to_planes(obs_b, device)
                    if normalizer is not None:
                        planes_b = normalizer.normalize(planes_b)
                    af_b = _to_model_tensor(obs_b["action_features"], device)
                    mask_b = torch.from_numpy(obs_b["mask"]).to(device=device)
                    logits_b = _model_policy_logits(actor, planes_b, af_b)
                    env_b.step_async(
                        _select_eval_actions(
                            logits_b, mask_b, temperature=temperature, generator=generator
                        )
                    )

                    res_a = env_a.step_wait()
                    res_b = env_b.step_wait()
                    obs_a = res_a.obs
                    obs_b = res_b.obs
                    scores_a = res_a.score
                    scores_b = res_b.score
            all_scores = np.concatenate((scores_a, scores_b))
        else:
            obs = eval_envs.reset(int(args.eval_seed_start), int(args.eval_seed_stride))
            all_scores = np.zeros(eval_envs.num_envs, dtype=np.int64)
            with torch.inference_mode():
                for _ in range(EPISODE_STEPS):
                    planes = _obs_to_planes(obs, device)
                    if normalizer is not None:
                        planes = normalizer.normalize(planes)
                    af = _to_model_tensor(obs["action_features"], device)
                    mask = torch.from_numpy(obs["mask"]).to(device=device)
                    logits = _model_policy_logits(actor, planes, af)
                    result = eval_envs.step(
                        _select_eval_actions(
                            logits, mask, temperature=temperature, generator=generator
                        )
                    )
                    obs = result.obs
                    all_scores = result.score
    finally:
        if was_training:
            raw_model.train()

    seed_scores = tuple(
        (int(args.eval_seed_start) + i * int(args.eval_seed_stride), int(all_scores[i]))
        for i in range(int(args.eval_seed_num))
    )
    return FixedSeedEvaluation(seed_scores, time.perf_counter() - started)


def _learning_rate(args: argparse.Namespace, global_step: int) -> float:
    """Return horizon-free power-law LR with optional linear cooldown after lr_decay_start_step."""
    if args.lr_min_ratio >= 1.0:
        return float(args.lr)
    t0 = float(args.lr_power_t0)
    exponent = float(args.lr_power_exponent)
    floor_lr = float(args.lr) * float(args.lr_min_ratio)

    def _power_at(step: float) -> float:
        lr_val = float(args.lr) * ((1.0 + max(step, 0.0) / t0) ** (-exponent))
        return max(floor_lr, lr_val)

    decay_start_step = args.lr_decay_start_step
    if decay_start_step is not None and global_step > decay_start_step:
        decay_steps = float(args.total_steps - decay_start_step)
        if decay_steps > 0.0:
            start_lr = _power_at(float(decay_start_step))
            progress = min(max((global_step - decay_start_step) / decay_steps, 0.0), 1.0)
            return float(start_lr + (floor_lr - start_lr) * progress)
    return _power_at(float(global_step))


def _set_optimizer_lr(optimizer: OptimizerLike, lr: float) -> None:
    if isinstance(optimizer, HybridModularOptimizer):
        optimizer.lr = lr
    elif isinstance(optimizer, torch.optim.Optimizer):
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr


def _compute_advantages(
    rollout: dict[str, torch.Tensor], args: argparse.Namespace, device: torch.device
) -> torch.Tensor:
    """Compute normalized GAE, optionally per-step and blended with same-seed max_rel GRPO."""
    raw_advantages = rollout["advantages"].to(device)
    if args.per_step_adv_norm:
        step_mean = raw_advantages.mean(dim=1, keepdim=True)
        step_std = raw_advantages.std(dim=1, unbiased=False, keepdim=True)
        gae_adv = ((raw_advantages - step_mean) / (step_std + args.adv_norm_floor)).flatten()
    else:
        flat = raw_advantages.flatten()
        gae_adv = (flat - flat.mean()) / (flat.std(unbiased=False) + 1e-8)
    if args.grpo_weight <= 0.0 or args.seed_group_size <= 1:
        return gae_adv
    if not rollout["dones"][-1].bool().all():
        raise ValueError("GRPO requires every environment to finish on the final rollout step")
    num_envs = raw_advantages.shape[1]
    final_scores = rollout["scores"][-1].float().to(device) / 100_000.0
    grouped = final_scores.reshape(num_envs // args.seed_group_size, args.seed_group_size)
    g_max = grouped.amax(dim=1, keepdim=True)
    rel = grouped / (g_max + 1e-3)
    raw_rel = rel - rel.mean(dim=1, keepdim=True)
    group_adv = raw_rel / (raw_rel.std(unbiased=False) + 1e-6)
    grpo_adv = group_adv.reshape(1, num_envs).expand_as(raw_advantages).flatten()
    return (1.0 - args.grpo_weight) * gae_adv + args.grpo_weight * grpo_adv


def update_model(
    model: nn.Module,
    raw_model: PPOModel,
    optimizer: OptimizerLike,
    rollout: dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
    master_weights: FP32MasterWeights,
    entropy_coef: float | None = None,
    *,
    policy_model: nn.Module | None = None,
) -> dict[str, float]:
    active_entropy_coef = args.entropy_coef if entropy_coef is None else entropy_coef
    obs_spatial = rollout["obs_spatial"].flatten(0, 1).to(device)
    obs_scalars = rollout["obs_scalars"].flatten(0, 1).to(device)
    static_coords = rollout.get("static_coords")
    if static_coords is not None:
        static_coords = static_coords.to(device)
    batch_size = obs_spatial.shape[0]
    critic_features = rollout["critic_features"].flatten(0, 1).to(device)
    all_action_features = (
        rollout["action_features"].flatten(0, 1).to(device)
        if "action_features" in rollout
        else None
    )
    actions = rollout["actions"].flatten().to(device)
    old_logprobs = rollout["logprobs"].flatten().to(device)
    advantages = _compute_advantages(rollout, args, device)
    returns = rollout["returns"].flatten().to(device)
    masks = rollout["masks"].flatten(0, 1).to(device)
    minibatch_size = min(args.minibatch_size, batch_size)
    total_keys = (
        "policy_loss",
        "value_loss",
        "entropy",
        "clip_frac",
        "weighted_policy_loss",
        "weighted_value_loss",
        "entropy_loss",
        "total_loss",
    )
    totals_tensor = torch.zeros(len(total_keys), device=device, dtype=torch.float64)
    norm_entropy_acc = NormalizedEntropyAccumulator()
    count = 0
    grad_norm = 0.0
    forward_seconds = 0.0
    backward_seconds = 0.0
    current_behavior_approx_kl_total = torch.zeros((), device=device, dtype=torch.float64)
    current_behavior_approx_kl_count = 0
    max_abs_log_ratio_tensor = torch.zeros((), device=device, dtype=torch.float64)
    logits_max_abs_tensor = torch.zeros((), device=device, dtype=torch.float64)
    value_max_abs_tensor = torch.zeros((), device=device, dtype=torch.float64)
    trust_region_stop_count = 0
    trust_region_stopped = False
    modula_trust_region = isinstance(optimizer, HybridModularOptimizer)
    use_normalized_entropy = args.normalized_entropy or args.entropy_target_start is not None
    permutation = None
    for _ in range(args.epochs):
        permutation = torch.randperm(batch_size, device=device)
        for start in range(0, batch_size, minibatch_size):
            index = permutation[start : start + minibatch_size]
            started = time.perf_counter()
            minibatch_obs = reconstruct_planes(
                obs_spatial[index], obs_scalars[index], static_coords=static_coords
            )
            minibatch_af = None if all_action_features is None else all_action_features[index]
            logits, value = _model_forward(
                model, minibatch_obs, critic_features[index], minibatch_af
            )
            with torch.no_grad():
                logits_max_abs_tensor = torch.maximum(
                    logits_max_abs_tensor, logits.detach().float().abs().max().to(torch.float64)
                )
                value_max_abs_tensor = torch.maximum(
                    value_max_abs_tensor, value.detach().float().abs().max().to(torch.float64)
                )
            dist = Categorical(logits=logits.float().masked_fill(~masks[index], -1e9))
            new_logprob = dist.log_prob(actions[index])
            policy = policy_surrogate(
                new_logprob=new_logprob,
                behavior_logprob=old_logprobs[index],
                advantages=advantages[index],
                clip=args.clip,
                max_abs_log_ratio=20.0 if modula_trust_region else None,
                target_kl=args.modula_target_kl if modula_trust_region else None,
            )
            max_abs_log_ratio_tensor = torch.maximum(
                max_abs_log_ratio_tensor, policy.max_abs_log_ratio.to(torch.float64)
            )
            if policy.current_behavior_approx_kl is not None:
                current_behavior_approx_kl_total = (
                    current_behavior_approx_kl_total
                    + policy.current_behavior_approx_kl.to(torch.float64)
                )
                current_behavior_approx_kl_count += 1
            if policy.stop_reason is not None:
                trust_region_stop_count += 1
                trust_region_stopped = True
                break
            assert policy.loss is not None
            assert policy.clipping_ratio is not None
            policy_loss = policy.loss
            ratio = policy.clipping_ratio
            value_loss = 0.5 * (value.float() - returns[index]).square().mean()
            raw_entropy = dist.entropy()
            entropy = raw_entropy.mean()
            norm_entropy = norm_entropy_acc.add(raw_entropy, masks[index])
            entropy_term = norm_entropy if use_normalized_entropy else entropy
            weighted_policy_loss = policy_loss
            weighted_value_loss = args.value_coef * value_loss
            entropy_loss = -active_entropy_coef * entropy_term
            loss = weighted_policy_loss + weighted_value_loss + entropy_loss
            forward_seconds += time.perf_counter() - started
            if not bool(torch.isfinite(loss).item()):
                log_ratio = policy.current_behavior_log_ratio
                raise FloatingPointError(
                    "non-finite PPO loss before backward: "
                    f"policy_loss={policy_loss.item()} value_loss={value_loss.item()} "
                    f"entropy={entropy.item()} log_ratio_min={log_ratio.min().item()} "
                    f"log_ratio_max={log_ratio.max().item()} "
                    f"logits=({tensor_range(logits)}) value=({tensor_range(value)})"
                )
            raw_model.zero_grad(set_to_none=True)
            optimizer.zero_grad(set_to_none=True)
            started = time.perf_counter()
            loss.backward()
            backward_seconds += time.perf_counter() - started
            master_weights.copy_gradients_from_model()
            if isinstance(optimizer, HybridModularOptimizer):
                grad_norm = optimizer.validate_gradients()
            else:
                try:
                    grad_norm = float(
                        nn.utils.clip_grad_norm_(
                            master_weights.parameters, args.max_grad_norm, error_if_nonfinite=True
                        )
                    )
                except RuntimeError as error:
                    raise FloatingPointError(
                        "non-finite gradient at master parameter "
                        f"{master_weights.first_nonfinite_gradient()}"
                    ) from error
            optimizer.step()
            master_weights.copy_master_to_model()
            with torch.no_grad():
                totals_tensor.add_(
                    torch.stack(
                        (
                            policy_loss.detach(),
                            value_loss.detach(),
                            entropy.detach(),
                            (ratio.sub(1.0).abs() > args.clip).float().mean(),
                            weighted_policy_loss.detach(),
                            weighted_value_loss.detach(),
                            entropy_loss.detach(),
                            loss.detach(),
                        )
                    ).to(torch.float64)
                )
            count += 1
        if trust_region_stopped:
            break
    post_update_entropy_stats: dict[str, float] = {}
    if args.entropy_target_start is not None and permutation is not None:
        # Reuse the shuffled rollout indices without consuming additional training RNG.
        post_update_entropy = NormalizedEntropyAccumulator()
        actor = raw_model if policy_model is None else policy_model
        started = time.perf_counter()
        with torch.inference_mode():
            for index in permutation[: 4 * minibatch_size].split(minibatch_size):
                sample_obs = reconstruct_planes(
                    obs_spatial[index], obs_scalars[index], static_coords=static_coords
                )
                sample_af = None if all_action_features is None else all_action_features[index]
                sample_mask = masks[index]
                logits = _model_policy_logits(actor, sample_obs, sample_af)
                dist = Categorical(logits=logits.float().masked_fill(~sample_mask, -1e9))
                post_update_entropy.add(dist.entropy(), sample_mask)
            post_update_entropy_stats = post_update_entropy.stats()
        forward_seconds += time.perf_counter() - started
    summary_scalars = (
        torch.cat(
            (
                totals_tensor,
                torch.stack(
                    (
                        current_behavior_approx_kl_total,
                        max_abs_log_ratio_tensor,
                        logits_max_abs_tensor,
                        value_max_abs_tensor,
                    )
                ),
            )
        )
        .cpu()
        .tolist()
    )
    totals = {
        key: float(value) / max(count, 1)
        for key, value in zip(total_keys, summary_scalars[: len(total_keys)], strict=True)
    }
    (
        current_behavior_approx_kl_sum,
        max_abs_log_ratio,
        logits_max_abs,
        value_max_abs,
    ) = (float(v) for v in summary_scalars[len(total_keys) :])
    return (
        totals
        | norm_entropy_acc.stats()
        | {f"post_update_{key}": value for key, value in post_update_entropy_stats.items()}
        | {
            "grad_norm": grad_norm,
            "forward_seconds": forward_seconds,
            "backward_seconds": backward_seconds,
            "current_behavior_approx_kl": current_behavior_approx_kl_sum
            / max(current_behavior_approx_kl_count, 1),
            "max_abs_log_ratio": max_abs_log_ratio,
            "trust_region_stop_count": float(trust_region_stop_count),
            "logits_max_abs": logits_max_abs,
            "value_max_abs": value_max_abs,
        }
        | optimizer_metrics(optimizer)
    )


def main() -> None:
    args = parse_args()
    args.run_dir = prepare_run_dir(artifact_dir=args.artifact_dir, resume_dir=args.resume_dir)
    saved_config = config_for_save(vars(args), runtime_keys=RUNTIME_KEYS)
    seed_cursor = TrainingSeedCursor(args.seed_start, args.seed_stride)
    torch.manual_seed(args.seed_start)
    np.random.seed(args.seed_start % (1 << 32))
    device = torch.device(args.device)
    raw_model = create_model(args, device)
    print(f"model parameters: {sum(p.numel() for p in raw_model.parameters()):,}")
    master_weights = FP32MasterWeights(raw_model)
    optimizer = build_optimizer(model=raw_model, master_weights=master_weights, config=vars(args))
    if (
        isinstance(optimizer, HybridModularOptimizer)
        and args.modula_initialize
        and args.resume_dir is None
    ):
        optimizer.initialize_modular_parameters()
        master_weights.copy_master_to_model()
    scaler = PerMURewardScaler() if args.reward_scale else None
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
        master_state = checkpoint.extras.get("master_weights")
        if not isinstance(master_state, (dict, list)):
            raise ValueError("checkpoint extras missing master_weights")
        master_weights.load_state_dict(master_state)
        master_weights.copy_master_to_model()
        scaler_state = checkpoint.extras.get("reward_scaler")
        if scaler is not None and scaler_state is not None:
            if not isinstance(scaler_state, dict):
                raise ValueError("checkpoint reward_scaler state must be an object")
            scaler.load_state_dict(scaler_state)
        entropy_state = checkpoint.extras.get("entropy_controller")
        if entropy_controller is not None and entropy_state is not None:
            if not isinstance(entropy_state, dict):
                raise ValueError("checkpoint entropy_controller state must be an object")
            entropy_controller.load_state_dict(entropy_state)
        if args.total_steps <= global_step:
            raise ValueError("total_steps must exceed resumed global_step")
    stop_step = args.total_steps if args.stop_after_steps is None else args.stop_after_steps
    if stop_step <= global_step:
        raise ValueError("stop_after_steps must exceed resumed global_step")
    if isinstance(optimizer, HybridModularOptimizer) and device.type == "cuda":
        optimizer.enable_cuda_graph()
    env_config = {
        "fixed_m": args.fixed_m,
        "fixed_u": args.fixed_u,
        "pf_particles": args.pf_particles,
        "seed_group_size": args.seed_group_size,
    }
    use_double_buffer = args.num_envs >= 2 and args.num_envs % (2 * args.seed_group_size) == 0
    env: RustVecEnv | None = None
    env_pair: tuple[RustVecEnv, RustVecEnv] | None = None
    obs: dict[str, np.ndarray] | None = None
    obs_pair: tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None = None
    if use_double_buffer:
        half_envs = args.num_envs // 2
        half_workers = (
            max(1, (os.cpu_count() or 2) // 2)
            if args.env_workers == 0
            else max(1, args.env_workers // 2)
        )
        env_a = RustVecEnv(
            cargo_server_command(RL_TOOLS_MANIFEST),
            half_envs,
            config=env_config,
            workers=half_workers,
            seed_start=seed_cursor.allocate_block(half_envs),
            seed_stride=args.seed_stride,
            cwd=ROOT,
        )
        try:
            env_b = RustVecEnv(
                cargo_server_command(RL_TOOLS_MANIFEST),
                half_envs,
                config=env_config,
                workers=half_workers,
                seed_start=seed_cursor.allocate_block(half_envs),
                seed_stride=args.seed_stride,
                cwd=ROOT,
            )
        except BaseException:
            env_a.close()
            raise
        env_pair = (env_a, env_b)
        obs_pair = (env_a.obs, env_b.obs)
        sample_obs = env_a.obs
    else:
        env = RustVecEnv(
            cargo_server_command(RL_TOOLS_MANIFEST),
            args.num_envs,
            config=env_config,
            workers=args.env_workers,
            seed_start=seed_cursor.allocate_block(args.num_envs),
            seed_stride=args.seed_stride,
            cwd=ROOT,
        )
        obs = env.obs
        sample_obs = env.obs
    model: nn.Module = cast(nn.Module, torch.compile(raw_model) if args.compile else raw_model)
    policy_model: nn.Module = cast(
        nn.Module, torch.compile(raw_model.policy) if args.compile else raw_model.policy
    )
    value_model: nn.Module = cast(
        nn.Module, torch.compile(raw_model.value) if args.compile else raw_model.value
    )
    rollout_buffer = _make_rollout_buffer(args, device, sample_obs)
    eval_envs: RustVecEnv | tuple[RustVecEnv, RustVecEnv] | None = None
    if args.eval_enabled:
        eval_env_config = {
            "fixed_m": args.fixed_m,
            "fixed_u": args.fixed_u,
            "pf_particles": (
                args.pf_particles if args.eval_pf_particles is None else args.eval_pf_particles
            ),
            "seed_group_size": 1,
        }
        if args.eval_seed_num >= 2 and args.eval_seed_num % 2 == 0:
            eval_half = args.eval_seed_num // 2
            eval_half_workers = (
                max(1, (os.cpu_count() or 2) // 2)
                if args.env_workers == 0
                else max(1, args.env_workers // 2)
            )
            eval_env_a = RustVecEnv(
                cargo_server_command(RL_TOOLS_MANIFEST),
                eval_half,
                config=eval_env_config,
                workers=eval_half_workers,
                seed_start=args.eval_seed_start,
                seed_stride=args.eval_seed_stride,
                cwd=ROOT,
            )
            try:
                eval_env_b = RustVecEnv(
                    cargo_server_command(RL_TOOLS_MANIFEST),
                    eval_half,
                    config=eval_env_config,
                    workers=eval_half_workers,
                    seed_start=args.eval_seed_start + eval_half * args.eval_seed_stride,
                    seed_stride=args.eval_seed_stride,
                    cwd=ROOT,
                )
            except BaseException:
                eval_env_a.close()
                raise
            eval_envs = (eval_env_a, eval_env_b)
        else:
            eval_envs = RustVecEnv(
                cargo_server_command(RL_TOOLS_MANIFEST),
                args.eval_seed_num,
                config=eval_env_config,
                workers=args.env_workers,
                seed_start=args.eval_seed_start,
                seed_stride=args.eval_seed_stride,
                cwd=ROOT,
            )
    eval_interval = (
        args.checkpoint_interval_updates
        if args.eval_interval_updates is None
        else args.eval_interval_updates
    )
    started = time.time()
    timing_totals = {
        "forward_seconds": 0.0,
        "critic_forward_seconds": 0.0,
        "backward_seconds": 0.0,
        "env_step_seconds": 0.0,
    }
    wandb_run = None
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
        update_run_state(
            args.run_dir,
            global_step=global_step,
            update=update,
            wandb_run_id=None if wandb_run is None else wandb_run.id,
        )
        while global_step < stop_step:
            if env_pair is not None and obs_pair is not None:
                rollout, obs_pair, rollout_timing = collect_rollout_double_buffered(
                    model,
                    env_pair,
                    obs_pair,
                    seed_cursor,
                    args,
                    device,
                    scaler,
                    rollout_buffer,
                    policy_model=policy_model,
                    value_model=value_model,
                )
            else:
                assert env is not None and obs is not None
                rollout, obs, rollout_timing = collect_rollout(
                    model,
                    env,
                    obs,
                    seed_cursor,
                    args,
                    device,
                    scaler,
                    rollout_buffer,
                    policy_model=policy_model,
                    value_model=value_model,
                )
            current_lr = _learning_rate(args, global_step)
            _set_optimizer_lr(optimizer, current_lr)
            current_entropy_coef = (
                entropy_controller.coef
                if entropy_controller is not None
                else float(args.entropy_coef)
            )
            stats = update_model(
                model,
                raw_model,
                optimizer,
                rollout,
                args,
                device,
                master_weights,
                entropy_coef=current_entropy_coef,
                policy_model=policy_model,
            )
            entropy_update = (
                entropy_controller.update(
                    stats["post_update_normalized_entropy"],
                    progress=global_step / max(args.total_steps, 1),
                )
                if entropy_controller is not None
                and stats.get("post_update_normalized_entropy_valid_count", 0.0) > 0.0
                else None
            )
            timing_totals["forward_seconds"] += (
                rollout_timing["forward_seconds"] + stats["forward_seconds"]
            )
            timing_totals["critic_forward_seconds"] += rollout_timing["critic_forward_seconds"]
            timing_totals["backward_seconds"] += stats["backward_seconds"]
            timing_totals["env_step_seconds"] += rollout_timing["env_step_seconds"]
            global_step += args.num_envs * args.rollout_steps
            update += 1
            checkpoint_path = None
            if update % args.checkpoint_interval_updates == 0 or global_step >= stop_step:
                checkpoint_path = save_training_checkpoint(
                    args.run_dir,
                    model=raw_model,
                    optimizer=optimizer,
                    config=saved_config,
                    progress=TrainingProgress(global_step=global_step, update=update),
                    extras={
                        "seed_cursor": seed_cursor.state_dict(),
                        "reward_scaler": None if scaler is None else scaler.state_dict(),
                        "master_weights": master_weights.state_dict(),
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
            metrics |= {f"timing/{key}_total": value for key, value in timing_totals.items()}
            metrics["train/current_behavior_approx_kl"] = stats["current_behavior_approx_kl"]
            metrics["train/next_seed_start"] = seed_cursor.next_seed_start
            metrics["train/lr"] = current_lr
            metrics |= entropy_metrics(
                stats, entropy_coef=current_entropy_coef, entropy_update=entropy_update
            )
            if stats.get("post_update_normalized_entropy_valid_count", 0.0) > 0.0:
                metrics["train/post_update_normalized_entropy"] = stats[
                    "post_update_normalized_entropy"
                ]
            eval_suffix = ""
            if eval_envs is not None and (update % eval_interval == 0 or global_step >= stop_step):
                eval_result = run_fixed_seed_evaluation(
                    model,
                    raw_model,
                    eval_envs,
                    args,
                    device,
                    policy_model=policy_model,
                )
                eval_metrics = build_evaluation_metrics(
                    eval_result, temperature=args.eval_temperature
                )
                metrics |= eval_metrics
                if checkpoint_path is not None:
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
                eval_suffix = (
                    f" eval_score_mean={eval_metrics['eval/score_mean']:.1f}"
                    f" eval_sec={eval_metrics['eval/elapsed_sec']:.2f}"
                )
            update_run_state(
                args.run_dir,
                global_step=global_step,
                update=update,
                wandb_run_id=None if wandb_run is None else wandb_run.id,
            )
            score_mean = metrics.get("episode/score_mean", float("nan"))
            print(
                f"update={update} step={global_step} fps={metrics['summary/fps']:.1f} "
                f"score_mean={score_mean:.1f} "
                f"mean_reward={metrics['train/mean_reward']:.5f} "
                f"policy_loss={stats['policy_loss']:.5f} value_loss={stats['value_loss']:.5f} "
                f"entropy={stats['entropy']:.5f} norm_ent={stats['normalized_entropy']:.4f} "
                f"ent_coef={current_entropy_coef:.6f} lr={current_lr:.6f} "
                f"checkpoint={checkpoint_path}{eval_suffix}",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log(metrics, step=global_step)
    finally:
        if eval_envs is not None:
            if isinstance(eval_envs, tuple):
                eval_envs[0].close()
                eval_envs[1].close()
            else:
                eval_envs.close()
        if env_pair is not None:
            env_pair[0].close()
            env_pair[1].close()
        if env is not None:
            env.close()
        finish_wandb(wandb_run)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--stop-after-steps",
        type=int,
        help="Checkpoint and exit early without rescaling schedules.",
    )
    parser.add_argument("--resume-dir", type=Path, default=argparse.SUPPRESS)
    for key, default in DEFAULT_CONFIG.items():
        if key in WANDB_CONFIG_KEYS:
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
        elif default is None:
            arg_type: type[int] | type[float] | type[str]
            if key in {
                "fixed_m",
                "fixed_u",
                "eval_interval_updates",
                "eval_pf_particles",
                "lr_decay_start_step",
            }:
                arg_type = int
            elif key in ENTROPY_FLOAT_OPTIONAL_KEYS:
                arg_type = float
            else:
                arg_type = str
            parser.add_argument(
                option,
                dest=key,
                type=arg_type,
                default=argparse.SUPPRESS,
            )
        elif isinstance(default, int):
            parser.add_argument(option, dest=key, type=int, default=argparse.SUPPRESS)
        elif isinstance(default, float):
            parser.add_argument(option, dest=key, type=float, default=argparse.SUPPRESS)
        elif isinstance(default, Path):
            parser.add_argument(option, dest=key, type=Path, default=argparse.SUPPRESS)
        else:
            parser.add_argument(option, dest=key, default=argparse.SUPPRESS)
    parser.add_argument(
        "--wandb",
        "--wandb-enabled",
        dest="wandb_enabled",
        action="store_true",
        default=argparse.SUPPRESS,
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
        "--wandb-mode", choices=("online", "offline", "disabled"), default=argparse.SUPPRESS
    )
    parser.add_argument(
        "--wandb-tag", dest="wandb_tags", action="append", default=argparse.SUPPRESS
    )
    cli = vars(parser.parse_args(argv))
    config_path = cli.pop("config", None)
    stop_after_steps = cli.pop("stop_after_steps", None)
    resume_dir = cli.pop("resume_dir", None)
    if resume_dir is not None:
        saved = _load_migrated_saved_config(resume_dir)
        file_overrides = (
            load_toml_config(config_path, defaults=DEFAULT_CONFIG)
            if config_path is not None
            else {}
        )
        disallowed = sorted((set(file_overrides) | set(cli)) - RESUME_ALLOWED_OVERRIDE_KEYS)
        if disallowed:
            raise ValueError(
                "resume only allows approved training overrides; disallowed keys: "
                + ", ".join(disallowed)
            )
        base_defaults = {**DEFAULT_CONFIG, **saved}
        config = resolve_config(
            base_defaults,
            cli_values=cli,
            config_path=config_path,
            resume_dir=None,
            allowed_resume_override_keys=RESUME_ALLOWED_OVERRIDE_KEYS,
            path_keys=("artifact_dir",),
        )
    else:
        config = resolve_config(
            DEFAULT_CONFIG,
            cli_values=cli,
            config_path=config_path,
            resume_dir=None,
            allowed_resume_override_keys=RESUME_ALLOWED_OVERRIDE_KEYS,
            path_keys=("artifact_dir",),
        )
    config["resume_dir"] = resume_dir
    config["stop_after_steps"] = stop_after_steps
    if stop_after_steps is not None and not 0 < stop_after_steps <= config["total_steps"]:
        raise ValueError("stop_after_steps must be positive and at most total_steps")
    if not isinstance(config["env_workers"], int) or config["env_workers"] < 0:
        raise ValueError("env_workers must be a non-negative integer")
    if config["model_token_heads"] <= 0:
        raise ValueError("model_token_heads must be positive")
    if config["model_channels"] % (4 * config["model_token_heads"]):
        raise ValueError("model_channels must be divisible by four times model_token_heads")
    if config["checkpoint_interval_updates"] <= 0:
        raise ValueError("checkpoint_interval_updates must be positive")
    if config["eval_interval_updates"] is not None and config["eval_interval_updates"] <= 0:
        raise ValueError("eval_interval_updates must be positive")
    if config["eval_seed_start"] < 0:
        raise ValueError("eval_seed_start must be non-negative")
    if config["eval_seed_num"] <= 0:
        raise ValueError("eval_seed_num must be positive")
    if config["eval_seed_stride"] <= 0:
        raise ValueError("eval_seed_stride must be positive")
    if not math.isfinite(config["eval_temperature"]) or config["eval_temperature"] < 0.0:
        raise ValueError("eval_temperature must be finite and non-negative")
    if config["pf_particles"] <= 0:
        raise ValueError("pf_particles must be positive")
    if config["eval_pf_particles"] is not None and config["eval_pf_particles"] <= 0:
        raise ValueError("eval_pf_particles must be positive")
    if config["lr_decay_start_step"] is not None and not (
        0 <= config["lr_decay_start_step"] <= config["total_steps"]
    ):
        raise ValueError("lr_decay_start_step must be in [0, total_steps]")
    if config["lr_power_t0"] <= 0:
        raise ValueError("lr_power_t0 must be positive")
    if not math.isfinite(config["lr_power_exponent"]) or config["lr_power_exponent"] <= 0.0:
        raise ValueError("lr_power_exponent must be finite and positive")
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


if __name__ == "__main__":
    main()
