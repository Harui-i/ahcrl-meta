"""PPO-EWMA trainer for AHC061 using the shared Rust vector-environment protocol."""

import argparse
import copy
import json
import math
import os
import time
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
    load_initial_model,
    load_latest_training_checkpoint,
    optimizer_metrics,
    prepare_run_dir,
    resolve_config,
    save_training_checkpoint,
    update_run_state,
    write_config,
)
from ahcrl.training.ppo import policy_surrogate, tensor_range

from .encoder import (
    CATEGORICAL_EXCLUDED_CHANNELS,
    MAX_LEVEL,
    MAX_PLAYERS,
    NUM_PLANES,
    PLANE_M,
    PLANE_U,
    reconstruct_planes,
    split_planes,
)
from .model import PPOModel, RunningObservationNormalizer

ROOT = Path(__file__).resolve().parents[4]
RL_TOOLS_MANIFEST = ROOT / "contests" / "ahc-061" / "rl-tools" / "Cargo.toml"
MODEL_DTYPE = torch.bfloat16
VALID_LR_SCHEDULES = ("cosine", "wsd", "power")
VALID_GRPO_MODES = ("std", "max_rel")

EPISODE_STEPS = 100
DEFAULT_CONFIG: dict[str, Any] = {
    "num_envs": 64,
    "env_workers": 0,
    "total_steps": 200_000,
    "rollout_steps": 128,
    "seed_start": 0,
    "seed_stride": 1,
    "seed_group_size": 1,
    "grpo_weight": 0.0,
    "grpo_mode": "max_rel",
    "fixed_m": None,
    "fixed_u": None,
    "pf_particles": 16,
    "device": "auto",
    "compile": True,
    "lr": 3e-4,
    "lr_schedule": "power",
    "lr_warmup": False,
    "lr_warmup_fraction": 0.04,
    "lr_decay_fraction": 0.15,
    "lr_decay_start_step": None,
    "lr_power_t0": 150_000_000,
    "lr_power_exponent": 0.7,
    "lr_min_ratio": 1.0,
    "lr_resume_warmup_steps": 0,
    "lr_resume_warmup_start_step": None,
    "lr_resume_warmup_start_lr": None,
    "optimizer": "adamw",
    "weight_decay": 0.0,
    "modula_momentum": 0.95,
    "modula_nesterov": False,
    "modula_diagnostics_interval": 100,
    "modula_initialize": True,
    "modula_project": False,
    "modula_target_kl": 0.03,
    "gamma": 0.995,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "epochs": 4,
    "minibatch_size": 1024,
    "entropy_coef": 0.01,
    "entropy_coef_end": None,
    "entropy_schedule_start_fraction": 0.0,
    "distill_teacher_checkpoint": None,
    "distill_coef": 0.0,
    "distill_decay_steps": 100_000_000,
    "distill_decay_start_steps": 0,
    "distill_schedule_floor": 0.0,
    "distill_teacher_steps": 0,
    "distill_stop_after_teacher": False,
    "distill_epochs": 1,
    "distill_value_coef": 0.0,
    "distill_value_follow_policy_schedule": False,
    **ENTROPY_CONFIG_DEFAULTS,
    "value_coef": 0.5,
    "max_grad_norm": 0.5,
    "proximal_ewma": True,
    "proximal_ewma_com": 256.0,
    "reward_scale": True,
    "per_mu_reward_scale": True,
    "per_step_adv_norm": False,
    "adv_norm_floor": 0.02,
    "obs_norm": True,
    "obs_norm_epsilon": 1e-8,
    "artifact_dir": ROOT / "contests/ahc-061/artifacts/ppo",
    "checkpoint_interval_updates": 20,
    "eval_enabled": True,
    "eval_interval_updates": None,
    "eval_seed_start": 0,
    "eval_seed_num": 256,
    "eval_seed_stride": 1,
    "eval_temperature": 0.0,
    "eval_pf_particles": None,
    "model_channels": 64,
    "model_critic_channels": 0,
    "model_blocks": 4,
    "model_kernel_size": 3,
    "model_global_context": False,
    "model_grid_attention": False,
    "model_token_heads": 0,
    "wandb_enabled": False,
    "wandb_project": "ahcrl-meta",
    "wandb_entity": None,
    "wandb_name": None,
    "wandb_mode": "online",
    "wandb_tags": [],
}
RUNTIME_KEYS = {"run_dir", "resume_dir", "init_checkpoint", "stop_after_steps"}
RESUME_ALLOWED_OVERRIDE_KEYS = {
    "total_steps",
    "epochs",
    "lr",
    "lr_schedule",
    "lr_warmup",
    "lr_warmup_fraction",
    "lr_decay_fraction",
    "lr_decay_start_step",
    "lr_power_t0",
    "lr_power_exponent",
    "lr_min_ratio",
    "lr_resume_warmup_steps",
    "lr_resume_warmup_start_step",
    "lr_resume_warmup_start_lr",
    "grpo_weight",
    "grpo_mode",
    "entropy_coef",
    "entropy_coef_end",
    "entropy_schedule_start_fraction",
    "distill_coef",
    "distill_decay_steps",
    "distill_decay_start_steps",
    "distill_schedule_floor",
    "distill_value_coef",
    "distill_stop_after_teacher",
    "distill_value_follow_policy_schedule",
    *ENTROPY_RESUME_OVERRIDE_KEYS,
    "proximal_ewma",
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


class RunningRewardScaler:
    def __init__(self, epsilon: float = 1e-8) -> None:
        self.epsilon = epsilon
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def scale(self, rewards: torch.Tensor) -> torch.Tensor:
        values = rewards.detach().float().flatten()
        if values.numel():
            batch_count = int(values.numel())
            batch_mean = float(values.mean())
            batch_m2 = float((values - batch_mean).square().sum())
            if self.count == 0:
                self.count, self.mean, self.m2 = batch_count, batch_mean, batch_m2
            else:
                total = self.count + batch_count
                delta = batch_mean - self.mean
                self.mean += delta * batch_count / total
                self.m2 += batch_m2 + delta * delta * self.count * batch_count / total
                self.count = total
        return rewards / max((self.m2 / max(self.count, 1)) ** 0.5, self.epsilon)

    def state_dict(self) -> dict[str, float | int]:
        return {"epsilon": self.epsilon, "count": self.count, "mean": self.mean, "m2": self.m2}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("per_mu"):
            raise ValueError("cannot load per-MU reward_scaler state into RunningRewardScaler")
        self.epsilon = float(state["epsilon"])
        self.count = int(state["count"])
        self.mean = float(state["mean"])
        self.m2 = float(state["m2"])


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
    if "scalars" in obs:
        m_norm = torch.from_numpy(obs["scalars"][:, 1]).float()
        u_norm = torch.from_numpy(obs["scalars"][:, 2]).float()
    else:
        m_norm = torch.from_numpy(obs["planes"][:, PLANE_M, 0, 0]).float()
        u_norm = torch.from_numpy(obs["planes"][:, PLANE_U, 0, 0]).float()
    m_idx = (m_norm * MAX_PLAYERS).round().long().clamp(2, MAX_PLAYERS) - 2
    u_idx = (u_norm * MAX_LEVEL).round().long().clamp(1, MAX_LEVEL) - 1
    return u_idx * (MAX_PLAYERS - 1) + m_idx


class ProximalPolicyEWMA:
    """FP32で平均を保持し、actor専用の推論用モデルへ同期するproximal policy。"""

    def __init__(
        self,
        model: PPOModel,
        source_parameters: list[nn.Parameter],
        center_of_mass: float,
    ) -> None:
        if not math.isfinite(center_of_mass) or center_of_mass <= 0.0:
            raise ValueError("proximal_ewma_com must be finite and positive")
        self.center_of_mass = center_of_mass
        self.decay = center_of_mass / (center_of_mass + 1.0)
        self.model = copy.deepcopy(model.policy)
        self.model.eval()
        source_parameter_names = [
            name for name, parameter in model.named_parameters() if parameter.requires_grad
        ]
        if len(source_parameter_names) != len(source_parameters):
            raise ValueError("proximal model parameter count mismatch")
        self.parameter_indices = [
            index for index, name in enumerate(source_parameter_names) if name.startswith("policy.")
        ]
        proximal_parameters = dict(self.model.named_parameters())
        self.model_parameters = [
            proximal_parameters[source_parameter_names[index].removeprefix("policy.")]
            for index in self.parameter_indices
        ]
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.master_parameters = [
            source_parameters[index].detach().float().clone() for index in self.parameter_indices
        ]
        self.total_weight = 1.0
        self.weighted_age = 0.0
        self._copy_master_to_model()

    @torch.no_grad()
    def _copy_master_to_model(self) -> None:
        if self.model_parameters:
            torch._foreach_copy_(tuple(self.model_parameters), tuple(self.master_parameters))  # pyright: ignore[reportPrivateImportUsage]

    @torch.no_grad()
    def update(self, source_parameters: list[nn.Parameter]) -> None:
        if len(source_parameters) <= max(self.parameter_indices, default=-1):
            raise ValueError("proximal source parameter count mismatch")
        previous_weight = self.total_weight
        new_weight = 1.0 + self.decay * previous_weight
        previous_coefficient = self.decay * previous_weight / new_weight
        current_coefficient = 1.0 / new_weight
        if self.master_parameters:
            current_tensors = [
                source_parameters[index].detach()
                if source_parameters[index].dtype == torch.float32
                else source_parameters[index].detach().float()
                for index in self.parameter_indices
            ]
            torch._foreach_mul_(self.master_parameters, previous_coefficient)  # pyright: ignore[reportPrivateImportUsage]
            torch._foreach_add_(self.master_parameters, current_tensors, alpha=current_coefficient)  # pyright: ignore[reportPrivateImportUsage]
        self.weighted_age = self.decay * (self.weighted_age + previous_weight)
        self.total_weight = new_weight
        self._copy_master_to_model()

    @property
    def effective_center_of_mass(self) -> float:
        return self.weighted_age / self.total_weight

    @torch.no_grad()
    def parameter_rms(self, source_parameters: list[nn.Parameter]) -> float:
        squared_sum = torch.zeros((), device=self.master_parameters[0].device)
        count = 0
        if len(source_parameters) <= max(self.parameter_indices, default=-1):
            raise ValueError("proximal source parameter count mismatch")
        for proximal, index in zip(self.master_parameters, self.parameter_indices, strict=True):
            current = source_parameters[index]
            difference = current.detach().float() - proximal
            squared_sum.add_(difference.square().sum())
            count += difference.numel()
        return math.sqrt(float(squared_sum.item()) / max(count, 1))

    def state_dict(self) -> dict[str, Any]:
        return {
            "center_of_mass": self.center_of_mass,
            "total_weight": self.total_weight,
            "weighted_age": self.weighted_age,
            "master_parameters": [
                parameter.detach().cpu().clone() for parameter in self.master_parameters
            ],
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        saved_center_of_mass = float(state["center_of_mass"])
        if not math.isclose(saved_center_of_mass, self.center_of_mass):
            raise ValueError(
                "proximal EWMA center of mass mismatch: "
                f"checkpoint has {saved_center_of_mass}, configured {self.center_of_mass}"
            )
        saved_parameters = state["master_parameters"]
        if not isinstance(saved_parameters, list) or len(saved_parameters) != len(
            self.master_parameters
        ):
            raise ValueError("proximal EWMA parameter count mismatch")
        self.total_weight = float(state["total_weight"])
        self.weighted_age = float(state["weighted_age"])
        for parameter, saved in zip(self.master_parameters, saved_parameters, strict=True):
            if not isinstance(saved, torch.Tensor):
                raise ValueError("proximal EWMA parameters must be tensors")
            parameter.copy_(saved.to(device=parameter.device, dtype=torch.float32))
        self._copy_master_to_model()


def create_model(args: argparse.Namespace, device: torch.device) -> PPOModel:
    model = PPOModel(
        channels=args.model_channels,
        blocks=args.model_blocks,
        critic_channels=getattr(args, "model_critic_channels", 0),
        kernel_size=getattr(args, "model_kernel_size", 3),
        global_context=getattr(args, "model_global_context", False),
        grid_attention=getattr(args, "model_grid_attention", False),
        token_heads=getattr(args, "model_token_heads", 0),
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


def _proximal_policy_logits(
    model: nn.Module,
    observations: torch.Tensor,
    action_features: torch.Tensor | None = None,
) -> torch.Tensor:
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
    if "spatial_planes" in obs:
        return reconstruct_planes(
            _to_model_tensor(obs["spatial_planes"], device),
            _to_model_tensor(obs["scalars"], device),
        )
    return _to_model_tensor(obs["planes"], device)


def _batched_value_predictions(
    value_model: nn.Module,
    observations: torch.Tensor | None,
    critic_features: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    *,
    obs_spatial: torch.Tensor | None = None,
    obs_scalars: torch.Tensor | None = None,
    static_coords: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Evaluate the independent critic after actor-only rollout collection."""
    if obs_spatial is not None and obs_scalars is not None:
        rollout_steps, num_envs = obs_spatial.shape[:2]
        flat_spatial = obs_spatial.flatten(0, 1).to(device)
        flat_scalars = obs_scalars.flatten(0, 1).to(device)
        flat_observations = None
        total_items = flat_spatial.shape[0]
    else:
        assert observations is not None
        rollout_steps, num_envs = observations.shape[:2]
        flat_observations = observations.flatten(0, 1).to(device)
        flat_spatial = None
        flat_scalars = None
        total_items = flat_observations.shape[0]
    flat_critic_features = critic_features.flatten(0, 1).to(device)
    batch_size = min(max(int(args.minibatch_size) * 4, 4096), total_items)
    values: list[torch.Tensor] = []
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, total_items, batch_size):
            index = slice(start, start + batch_size)
            if flat_spatial is not None and flat_scalars is not None:
                chunk_obs = reconstruct_planes(
                    flat_spatial[index], flat_scalars[index], static_coords=static_coords
                )
            else:
                assert flat_observations is not None
                chunk_obs = flat_observations[index]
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
    fields: dict[str, RolloutFieldSpec] = {}
    if "spatial_planes" in obs:
        fields["obs_spatial"] = RolloutFieldSpec(
            tuple(obs["spatial_planes"].shape[1:]), model_dtype, model_device
        )
        fields["obs_scalars"] = RolloutFieldSpec(
            tuple(obs["scalars"].shape[1:]), model_dtype, model_device
        )
    else:
        fields["obs"] = RolloutFieldSpec(tuple(obs["planes"].shape[1:]), model_dtype, model_device)
    if "action_features" in obs:
        fields["action_features"] = RolloutFieldSpec(
            tuple(obs["action_features"].shape[1:]), model_dtype, model_device
        )
    if _distillation_enabled(args):
        fields["teacher_logits"] = RolloutFieldSpec(
            tuple(obs["mask"].shape[1:]), torch.float32, model_device
        )
        if getattr(args, "distill_value_coef", 0.0) > 0:
            fields["teacher_values"] = RolloutFieldSpec((), torch.float32, model_device)
    fields |= {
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
    if getattr(args, "per_mu_reward_scale", False):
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
    reward_scaler: RunningRewardScaler | PerMURewardScaler | None,
    forward_seconds: float,
    env_step_seconds: float,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    critic_forward_seconds = 0.0
    with torch.inference_mode():
        started = time.perf_counter()
        next_value = _model_value(critic, next_encoded, next_oracle).float().cpu()
        critic_forward_seconds += time.perf_counter() - started
    if "obs_spatial" in stored:
        stored["values"], elapsed = _batched_value_predictions(
            critic,
            None,
            stored["critic_features"],
            args,
            device,
            obs_spatial=stored["obs_spatial"],
            obs_scalars=stored["obs_scalars"],
            static_coords=static_coords,
        )
        if static_coords is not None:
            stored["static_coords"] = static_coords
    else:
        stored["values"], elapsed = _batched_value_predictions(
            critic,
            stored["obs"],
            stored["critic_features"],
            args,
            device,
        )
    critic_forward_seconds += elapsed
    raw_rewards = stored["rewards"]
    if isinstance(reward_scaler, PerMURewardScaler):
        scaled_rewards = reward_scaler.scale(raw_rewards, stored["mu_bucket"])
    elif reward_scaler is not None:
        scaled_rewards = reward_scaler.scale(raw_rewards)
    else:
        scaled_rewards = raw_rewards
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
    reward_scaler: RunningRewardScaler | PerMURewardScaler | None,
    rollout_buffer: RolloutBuffer | None = None,
    *,
    policy_model: nn.Module | None = None,
    value_model: nn.Module | None = None,
    teacher_model: PPOModel | None = None,
    teacher_behavior: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, np.ndarray], dict[str, float]]:
    if rollout_buffer is None:
        rollout_buffer = _make_rollout_buffer(args, device, obs)
    rollout_buffer.reset()
    compact = "spatial_planes" in obs
    has_action_features = "action_features" in obs
    actor = model if policy_model is None else policy_model
    critic = model if value_model is None else value_model
    normalizer = _observation_normalizer(model)
    forward_seconds = 0.0
    env_step_seconds = 0.0
    all_logits_finite = torch.tensor(True, device=device)
    last_static_coords: torch.Tensor | None = None
    for step in range(args.rollout_steps):
        mu_bucket = _extract_mu_bucket(obs) if getattr(args, "per_mu_reward_scale", False) else None
        encoded = _obs_to_planes(obs, device)
        oracle = _to_model_tensor(obs["critic_oracle"], device)
        teacher_obs = encoded
        if normalizer is not None:
            encoded = normalizer.update_and_normalize(encoded)
        action_features = (
            _to_model_tensor(obs["action_features"], device) if has_action_features else None
        )
        mask = torch.from_numpy(obs["mask"]).to(device=device)
        if device.type == "cpu":
            mask = mask.clone()
        started = time.perf_counter()
        with torch.inference_mode():
            if teacher_model is not None:
                teacher_logits = teacher_model.policy_logits(
                    teacher_obs, True, action_features
                ).float()
                if args.distill_value_coef > 0:
                    teacher_values = teacher_model.value_predictions(
                        teacher_obs, oracle, True
                    ).float()
            logits = _model_policy_logits(actor, encoded, action_features)
            all_logits_finite = all_logits_finite & torch.isfinite(logits).all()
            dist = Categorical(logits=logits.float().masked_fill(~mask, -1e9))
            behavior_dist = (
                Categorical(logits=teacher_logits.masked_fill(~mask, -1e9))
                if teacher_behavior
                else dist
            )
            action = behavior_dist.sample()
            logprob = dist.log_prob(action)
        action_cpu = action.cpu().numpy()
        forward_seconds += time.perf_counter() - started
        started = time.perf_counter()
        result = env.step(action_cpu)
        env_step_seconds += time.perf_counter() - started
        obs_fields: dict[str, torch.Tensor]
        if compact:
            spatial, scalars, last_static_coords = split_planes(encoded)
            obs_fields = {"obs_spatial": spatial, "obs_scalars": scalars}
        else:
            obs_fields = {"obs": encoded}
        if action_features is not None:
            obs_fields["action_features"] = action_features
        if teacher_model is not None:
            obs_fields["teacher_logits"] = teacher_logits
            if args.distill_value_coef > 0:
                obs_fields["teacher_values"] = teacher_values
        elif _distillation_enabled(args):
            obs_fields["teacher_logits"] = torch.zeros_like(mask, dtype=torch.float32)
            if args.distill_value_coef > 0:
                obs_fields["teacher_values"] = torch.zeros(mask.shape[0], device=device)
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
    reward_scaler: RunningRewardScaler | PerMURewardScaler | None,
    rollout_buffer: RolloutBuffer,
    *,
    policy_model: nn.Module | None = None,
    value_model: nn.Module | None = None,
    teacher_model: PPOModel | None = None,
    teacher_behavior: bool = False,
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
    compact = "spatial_planes" in obs_a
    has_action_features = "action_features" in obs_a
    actor = model if policy_model is None else policy_model
    critic = model if value_model is None else value_model
    normalizer = _observation_normalizer(model)
    forward_seconds = 0.0
    env_step_seconds = 0.0
    all_logits_finite = torch.tensor(True, device=device)
    last_static_coords: torch.Tensor | None = None
    for step in range(args.rollout_steps):
        # Half A: encode + policy forward -> launch env_a.step_async immediately
        mu_bucket_a = (
            _extract_mu_bucket(obs_a) if getattr(args, "per_mu_reward_scale", False) else None
        )
        encoded_a = _obs_to_planes(obs_a, device)
        oracle_a = _to_model_tensor(obs_a["critic_oracle"], device)
        teacher_obs_a = encoded_a
        if normalizer is not None:
            encoded_a = normalizer.update_and_normalize(encoded_a)
        action_features_a = (
            _to_model_tensor(obs_a["action_features"], device) if has_action_features else None
        )
        mask_a = torch.from_numpy(obs_a["mask"]).to(device=device)
        if device.type == "cpu":
            mask_a = mask_a.clone()
        started = time.perf_counter()
        with torch.inference_mode():
            if teacher_model is not None:
                teacher_logits_a = teacher_model.policy_logits(
                    teacher_obs_a, True, action_features_a
                ).float()
                if args.distill_value_coef > 0:
                    teacher_values_a = teacher_model.value_predictions(
                        teacher_obs_a, oracle_a, True
                    ).float()
            logits_a = _model_policy_logits(actor, encoded_a, action_features_a)
            all_logits_finite = all_logits_finite & torch.isfinite(logits_a).all()
            dist_a = Categorical(logits=logits_a.float().masked_fill(~mask_a, -1e9))
            behavior_a = (
                Categorical(logits=teacher_logits_a.masked_fill(~mask_a, -1e9))
                if teacher_behavior
                else dist_a
            )
            action_a = behavior_a.sample()
            logprob_a = dist_a.log_prob(action_a)
        action_a_cpu = action_a.cpu().numpy()
        forward_seconds += time.perf_counter() - started
        env_a.step_async(action_a_cpu)

        # Half B: runs on GPU while Rust process A steps in parallel
        mu_bucket_b = (
            _extract_mu_bucket(obs_b) if getattr(args, "per_mu_reward_scale", False) else None
        )
        encoded_b = _obs_to_planes(obs_b, device)
        oracle_b = _to_model_tensor(obs_b["critic_oracle"], device)
        teacher_obs_b = encoded_b
        if normalizer is not None:
            encoded_b = normalizer.update_and_normalize(encoded_b)
        action_features_b = (
            _to_model_tensor(obs_b["action_features"], device) if has_action_features else None
        )
        mask_b = torch.from_numpy(obs_b["mask"]).to(device=device)
        if device.type == "cpu":
            mask_b = mask_b.clone()
        started = time.perf_counter()
        with torch.inference_mode():
            if teacher_model is not None:
                teacher_logits_b = teacher_model.policy_logits(
                    teacher_obs_b, True, action_features_b
                ).float()
                if args.distill_value_coef > 0:
                    teacher_values_b = teacher_model.value_predictions(
                        teacher_obs_b, oracle_b, True
                    ).float()
            logits_b = _model_policy_logits(actor, encoded_b, action_features_b)
            all_logits_finite = all_logits_finite & torch.isfinite(logits_b).all()
            dist_b = Categorical(logits=logits_b.float().masked_fill(~mask_b, -1e9))
            behavior_b = (
                Categorical(logits=teacher_logits_b.masked_fill(~mask_b, -1e9))
                if teacher_behavior
                else dist_b
            )
            action_b = behavior_b.sample()
            logprob_b = dist_b.log_prob(action_b)
        action_b_cpu = action_b.cpu().numpy()
        forward_seconds += time.perf_counter() - started
        env_b.step_async(action_b_cpu)

        # Wait for A and B (launch async resets if any env finished)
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

        obs_fields: dict[str, torch.Tensor]
        if compact:
            spatial_a, scalars_a, _ = split_planes(encoded_a)
            spatial_b, scalars_b, last_static_coords = split_planes(encoded_b)
            obs_fields = {
                "obs_spatial": torch.cat((spatial_a, spatial_b), dim=0),
                "obs_scalars": torch.cat((scalars_a, scalars_b), dim=0),
            }
        else:
            obs_fields = {"obs": torch.cat((encoded_a, encoded_b), dim=0)}
        if action_features_a is not None and action_features_b is not None:
            obs_fields["action_features"] = torch.cat((action_features_a, action_features_b), dim=0)
        if teacher_model is not None:
            obs_fields["teacher_logits"] = torch.cat((teacher_logits_a, teacher_logits_b), dim=0)
            if args.distill_value_coef > 0:
                obs_fields["teacher_values"] = torch.cat(
                    (teacher_values_a, teacher_values_b), dim=0
                )
        elif _distillation_enabled(args):
            obs_fields["teacher_logits"] = torch.zeros(
                (args.num_envs, mask_a.shape[-1]), device=device
            )
            if args.distill_value_coef > 0:
                obs_fields["teacher_values"] = torch.zeros(args.num_envs, device=device)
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


def _base_learning_rate(args: argparse.Namespace, global_step: int) -> float:
    """Return the base learning rate at the current step (cosine, WSD, or power-law)."""
    if not args.lr_warmup and args.lr_min_ratio >= 1.0:
        return float(args.lr)
    warmup_steps = args.total_steps * args.lr_warmup_fraction if args.lr_warmup else 0.0
    if args.lr_warmup and global_step < warmup_steps:
        return float(args.lr * min(max(global_step / max(warmup_steps, 1.0), 0.0), 1.0))
    schedule = getattr(args, "lr_schedule", "cosine")
    if schedule == "wsd":
        if args.lr_min_ratio >= 1.0:
            return float(args.lr)
        decay_start_step = getattr(args, "lr_decay_start_step", None)
        if decay_start_step is not None:
            decay_start = max(warmup_steps, float(decay_start_step))
        else:
            decay_fraction = float(getattr(args, "lr_decay_fraction", 0.15))
            decay_start = max(warmup_steps, float(args.total_steps) * (1.0 - decay_fraction))
        if global_step <= decay_start:
            return float(args.lr)
        decay_steps = float(args.total_steps) - decay_start
        if decay_steps <= 0.0:
            return float(args.lr)
        progress = min(max((global_step - decay_start) / decay_steps, 0.0), 1.0)
        factor = 1.0 - progress
        return float(args.lr * (args.lr_min_ratio + (1.0 - args.lr_min_ratio) * factor))
    if schedule == "power":
        t0 = float(getattr(args, "lr_power_t0", 150_000_000))
        exponent = float(getattr(args, "lr_power_exponent", 0.7))
        floor_lr = float(args.lr) * float(args.lr_min_ratio)

        def _power_at(step: float) -> float:
            elapsed = max(step - warmup_steps, 0.0)
            lr_val = float(args.lr) * ((1.0 + elapsed / t0) ** (-exponent))
            return max(floor_lr, lr_val)

        decay_start_step = getattr(args, "lr_decay_start_step", None)
        if decay_start_step is not None:
            decay_start = max(warmup_steps, float(decay_start_step))
            if global_step > decay_start:
                decay_steps = float(args.total_steps) - decay_start
                if decay_steps > 0.0:
                    start_lr = _power_at(decay_start)
                    progress = min(max((global_step - decay_start) / decay_steps, 0.0), 1.0)
                    return float(start_lr + (floor_lr - start_lr) * progress)
        return _power_at(float(global_step))
    if schedule != "cosine":
        raise ValueError(f"Unsupported lr_schedule: {schedule!r}")
    decay_steps = max(args.total_steps - warmup_steps, 1.0)
    progress = min(max((global_step - warmup_steps) / decay_steps, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(args.lr * (args.lr_min_ratio + (1.0 - args.lr_min_ratio) * cosine))


def _learning_rate(args: argparse.Namespace, global_step: int) -> float:
    """Return the learning rate, optionally linearly warming up after resume."""
    base_lr = _base_learning_rate(args, global_step)
    resume_warmup_steps = int(getattr(args, "lr_resume_warmup_steps", 0))
    start_step = getattr(args, "lr_resume_warmup_start_step", None)
    start_lr = getattr(args, "lr_resume_warmup_start_lr", None)
    if (
        resume_warmup_steps > 0
        and start_step is not None
        and start_lr is not None
        and global_step < start_step + resume_warmup_steps
    ):
        alpha = min(max((global_step - start_step) / resume_warmup_steps, 0.0), 1.0)
        return float(start_lr + (base_lr - start_lr) * alpha)
    return base_lr


def _set_optimizer_lr(optimizer: OptimizerLike, lr: float) -> None:
    if isinstance(optimizer, HybridModularOptimizer):
        optimizer.lr = lr
    elif isinstance(optimizer, torch.optim.Optimizer):
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr


def _entropy_coef(args: argparse.Namespace, global_step: int) -> float:
    if args.entropy_coef_end is None:
        return float(args.entropy_coef)
    progress = min(max(global_step / max(args.total_steps, 1), 0.0), 1.0)
    return float(args.entropy_coef + (args.entropy_coef_end - args.entropy_coef) * progress)


def _entropy_schedule_progress(args: argparse.Namespace, global_step: int) -> float:
    progress = global_step / max(args.total_steps, 1)
    return (progress - args.entropy_schedule_start_fraction) / (
        1.0 - args.entropy_schedule_start_fraction
    )


def _distillation_enabled(args: argparse.Namespace) -> bool:
    return getattr(args, "distill_teacher_checkpoint", None) is not None and (
        getattr(args, "distill_coef", 0.0) > 0.0
        or getattr(args, "distill_value_coef", 0.0) > 0.0
        or getattr(args, "distill_teacher_steps", 0) > 0
    )


def _distill_schedule_factor(args: argparse.Namespace, global_step: int) -> float:
    if args.distill_stop_after_teacher and global_step >= args.distill_teacher_steps:
        return 0.0
    if args.distill_decay_steps == 0:
        return 1.0
    elapsed = max(0, global_step - args.distill_decay_start_steps)
    return max(args.distill_schedule_floor, 1.0 - elapsed / args.distill_decay_steps)


def _distill_coefficient(args: argparse.Namespace, global_step: int) -> float:
    return float(args.distill_coef * _distill_schedule_factor(args, global_step))


def _masked_categorical_kl(
    p_dist: Categorical, q_dist: Categorical, mask: torch.Tensor
) -> torch.Tensor:
    """Compute KL(p || q) over valid actions in log-probability space.

    PyTorch's ``kl_divergence`` for ``Categorical`` forces entries with
    ``q.probs == 0`` to ``inf`` even when ``q.logits`` is finite (e.g. float32
    underflow for sharp logits or masked-out actions). Evaluating in log-prob
    space over the valid mask avoids spurious ``inf`` values.
    """
    log_p = p_dist.logits
    log_q = q_dist.logits
    p_probs = torch.where(mask, p_dist.probs, torch.zeros_like(p_dist.probs))
    diff = torch.where(mask, log_p - log_q, torch.zeros_like(log_p))
    return (p_probs * diff).sum(dim=-1)


def _compute_advantages(
    rollout: dict[str, torch.Tensor], args: argparse.Namespace, device: torch.device
) -> torch.Tensor:
    """Compute normalized GAE, optionally per-step and blended with same-seed GRPO."""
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
    grpo_mode = getattr(args, "grpo_mode", "std")
    if grpo_mode == "std":
        g_mean = grouped.mean(dim=1, keepdim=True)
        g_std = grouped.std(dim=1, unbiased=False, keepdim=True)
        group_adv = (grouped - g_mean) / (g_std + 1e-3)
    elif grpo_mode == "max_rel":
        g_max = grouped.amax(dim=1, keepdim=True)
        rel = grouped / (g_max + 1e-3)
        raw_rel = rel - rel.mean(dim=1, keepdim=True)
        group_adv = raw_rel / (raw_rel.std(unbiased=False) + 1e-6)
    else:
        raise ValueError(f"Unsupported grpo_mode: {grpo_mode!r}")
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
    proximal_ewma: ProximalPolicyEWMA | None = None,
    proximal_model: nn.Module | None = None,
    entropy_coef: float | None = None,
    *,
    policy_model: nn.Module | None = None,
    distill_coef: float = 0.0,
    distill_value_coef: float = 0.0,
    teacher_value_scale: float = 1.0,
    distill_only: bool = False,
    update_epochs: int | None = None,
) -> dict[str, float]:
    if (proximal_ewma is None) != (proximal_model is None):
        raise ValueError("proximal EWMA state and model must be provided together")
    active_entropy_coef = args.entropy_coef if entropy_coef is None else entropy_coef
    compact_rollout = "obs_spatial" in rollout
    if compact_rollout:
        obs_spatial = rollout["obs_spatial"].flatten(0, 1).to(device)
        obs_scalars = rollout["obs_scalars"].flatten(0, 1).to(device)
        static_coords = rollout.get("static_coords")
        if static_coords is not None:
            static_coords = static_coords.to(device)
        observations = None
        batch_size = obs_spatial.shape[0]
    else:
        observations = rollout["obs"].flatten(0, 1).to(device)
        obs_spatial = None
        obs_scalars = None
        static_coords = None
        batch_size = observations.shape[0]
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
    teacher_logits_all = rollout.get("teacher_logits")
    if teacher_logits_all is not None:
        teacher_logits_all = teacher_logits_all.flatten(0, 1).to(device)
    teacher_values_all = rollout.get("teacher_values")
    if teacher_values_all is not None:
        teacher_values_all = teacher_values_all.flatten().to(device)
    minibatch_size = min(args.minibatch_size, batch_size)
    total_keys = (
        "policy_loss",
        "value_loss",
        "entropy",
        "clip_frac",
        "weighted_policy_loss",
        "weighted_value_loss",
        "entropy_loss",
        "distill_kl",
        "distill_value_loss",
        "total_loss",
    )
    totals_tensor = torch.zeros(len(total_keys), device=device, dtype=torch.float64)
    norm_entropy_acc = NormalizedEntropyAccumulator()
    count = 0
    grad_norm = 0.0
    forward_seconds = 0.0
    backward_seconds = 0.0
    proximal_forward_seconds = 0.0
    current_behavior_approx_kl_total = torch.zeros((), device=device, dtype=torch.float64)
    current_behavior_approx_kl_count = 0
    behavior_proximal_approx_kl_total = torch.zeros((), device=device, dtype=torch.float64)
    proximal_current_kl_total = torch.zeros((), device=device, dtype=torch.float64)
    proximal_behavior_ratio_sum = torch.zeros((), device=device, dtype=torch.float64)
    proximal_behavior_ratio_square_sum = torch.zeros((), device=device, dtype=torch.float64)
    proximal_behavior_ratio_min = torch.tensor(float("inf"), device=device, dtype=torch.float64)
    proximal_behavior_ratio_max = torch.tensor(float("-inf"), device=device, dtype=torch.float64)
    proximal_behavior_ratio_count = 0
    max_abs_log_ratio_tensor = torch.zeros((), device=device, dtype=torch.float64)
    logits_max_abs_tensor = torch.zeros((), device=device, dtype=torch.float64)
    value_max_abs_tensor = torch.zeros((), device=device, dtype=torch.float64)
    trust_region_stop_count = 0
    trust_region_stopped = False
    modula_trust_region = isinstance(optimizer, HybridModularOptimizer)
    use_normalized_entropy = args.normalized_entropy or args.entropy_target_start is not None
    permutation = None
    for _ in range(args.epochs if update_epochs is None else update_epochs):
        permutation = torch.randperm(batch_size, device=device)
        for start in range(0, batch_size, minibatch_size):
            index = permutation[start : start + minibatch_size]
            started = time.perf_counter()
            if compact_rollout:
                assert obs_spatial is not None and obs_scalars is not None
                minibatch_obs = reconstruct_planes(
                    obs_spatial[index], obs_scalars[index], static_coords=static_coords
                )
            else:
                assert observations is not None
                minibatch_obs = observations[index]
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
            proximal_logprob = None
            proximal_dist = None
            if proximal_model is not None and not distill_only:
                proximal_started = time.perf_counter()
                with torch.inference_mode():
                    proximal_logits = _proximal_policy_logits(
                        proximal_model, minibatch_obs, minibatch_af
                    )
                    proximal_dist = Categorical(
                        logits=proximal_logits.float().masked_fill(~masks[index], -1e9)
                    )
                    proximal_logprob = proximal_dist.log_prob(actions[index])
                proximal_forward_seconds += time.perf_counter() - proximal_started
            policy = policy_surrogate(
                new_logprob=new_logprob,
                behavior_logprob=new_logprob.detach() if distill_only else old_logprobs[index],
                advantages=advantages[index],
                clip=args.clip,
                proximal_logprob=proximal_logprob,
                max_abs_log_ratio=20.0 if modula_trust_region else None,
                target_kl=args.modula_target_kl
                if modula_trust_region and not distill_only
                else None,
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
            assert policy.proximal_behavior_ratio is not None
            policy_loss = policy.loss
            ratio = policy.clipping_ratio
            value_loss = 0.5 * (value.float() - returns[index]).square().mean()
            raw_entropy = dist.entropy()
            entropy = raw_entropy.mean()
            norm_entropy = norm_entropy_acc.add(raw_entropy, masks[index])
            entropy_term = norm_entropy if use_normalized_entropy else entropy
            weighted_policy_loss = policy_loss * (0.0 if distill_only else 1.0)
            weighted_value_loss = args.value_coef * value_loss * (0.0 if distill_only else 1.0)
            entropy_loss = -active_entropy_coef * entropy_term * (0.0 if distill_only else 1.0)
            distill_kl = torch.zeros((), device=device)
            if teacher_logits_all is not None and (
                distill_coef > 0 or distill_value_coef > 0 or not args.distill_stop_after_teacher
            ):
                with torch.no_grad():
                    teacher_dist = Categorical(
                        logits=teacher_logits_all[index].masked_fill(~masks[index], -1e9)
                    )
                distill_kl = _masked_categorical_kl(teacher_dist, dist, masks[index]).mean()
            distill_value_loss = torch.zeros((), device=device)
            if teacher_values_all is not None and (
                distill_value_coef > 0 or not args.distill_stop_after_teacher
            ):
                distill_value_loss = (
                    0.5
                    * (value.float() - teacher_values_all[index] * teacher_value_scale)
                    .square()
                    .mean()
                )
            loss = (
                weighted_policy_loss
                + weighted_value_loss
                + entropy_loss
                + distill_coef * distill_kl
                + distill_value_coef * distill_value_loss
            )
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
            if proximal_ewma is not None:
                proximal_ewma.update(master_weights.parameters)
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
                            distill_kl.detach(),
                            distill_value_loss.detach(),
                            loss.detach(),
                        )
                    ).to(torch.float64)
                )
                if proximal_logprob is not None and proximal_dist is not None:
                    behavior_proximal_approx_kl_total = behavior_proximal_approx_kl_total + (
                        old_logprobs[index] - proximal_logprob
                    ).mean().to(torch.float64)
                    proximal_current_kl_total = proximal_current_kl_total + _masked_categorical_kl(
                        proximal_dist, dist, masks[index]
                    ).mean().to(torch.float64)
                    importance_weight = policy.proximal_behavior_ratio
                    proximal_behavior_ratio_sum = (
                        proximal_behavior_ratio_sum + importance_weight.sum().to(torch.float64)
                    )
                    proximal_behavior_ratio_square_sum = (
                        proximal_behavior_ratio_square_sum
                        + importance_weight.square().sum().to(torch.float64)
                    )
                    proximal_behavior_ratio_min = torch.minimum(
                        proximal_behavior_ratio_min, importance_weight.min().to(torch.float64)
                    )
                    proximal_behavior_ratio_max = torch.maximum(
                        proximal_behavior_ratio_max, importance_weight.max().to(torch.float64)
                    )
                    proximal_behavior_ratio_count += importance_weight.numel()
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
                if compact_rollout:
                    assert obs_spatial is not None and obs_scalars is not None
                    sample_obs = reconstruct_planes(
                        obs_spatial[index], obs_scalars[index], static_coords=static_coords
                    )
                else:
                    assert observations is not None
                    sample_obs = observations[index]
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
                        behavior_proximal_approx_kl_total,
                        proximal_current_kl_total,
                        proximal_behavior_ratio_sum,
                        proximal_behavior_ratio_square_sum,
                        proximal_behavior_ratio_min,
                        proximal_behavior_ratio_max,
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
        behavior_proximal_approx_kl_sum,
        proximal_current_kl_sum,
        proximal_ratio_sum,
        proximal_ratio_square_sum,
        proximal_ratio_min,
        proximal_ratio_max,
    ) = (float(v) for v in summary_scalars[len(total_keys) :])
    result = (
        totals
        | norm_entropy_acc.stats()
        | {f"post_update_{key}": value for key, value in post_update_entropy_stats.items()}
        | {
            "grad_norm": grad_norm,
            "forward_seconds": forward_seconds,
            "backward_seconds": backward_seconds,
            "proximal_forward_seconds": proximal_forward_seconds,
            "current_behavior_approx_kl": current_behavior_approx_kl_sum
            / max(current_behavior_approx_kl_count, 1),
            "max_abs_log_ratio": max_abs_log_ratio,
            "trust_region_stop_count": float(trust_region_stop_count),
            "logits_max_abs": logits_max_abs,
            "value_max_abs": value_max_abs,
        }
        | optimizer_metrics(optimizer)
    )
    if proximal_ewma is not None:
        ratio_count = max(proximal_behavior_ratio_count, 1)
        ratio_mean = proximal_ratio_sum / ratio_count
        ratio_variance = max(
            proximal_ratio_square_sum / ratio_count - ratio_mean * ratio_mean,
            0.0,
        )
        result |= {
            "behavior_proximal_approx_kl": behavior_proximal_approx_kl_sum / max(count, 1),
            "proximal_current_kl": proximal_current_kl_sum / max(count, 1),
            "proximal_behavior_ratio_mean": ratio_mean,
            "proximal_behavior_ratio_std": math.sqrt(ratio_variance),
            "proximal_behavior_ratio_min": proximal_ratio_min
            if proximal_behavior_ratio_count
            else 0.0,
            "proximal_behavior_ratio_max": proximal_ratio_max
            if proximal_behavior_ratio_count
            else 0.0,
            "proximal_behavior_ratio_ess_fraction": proximal_ratio_sum**2
            / max(
                ratio_count * proximal_ratio_square_sum,
                torch.finfo(torch.float64).tiny,
            ),
            "current_proximal_parameter_rms": proximal_ewma.parameter_rms(
                master_weights.parameters
            ),
            "proximal_ewma_effective_com": proximal_ewma.effective_center_of_mass,
        }
    return result


def main() -> None:
    args = parse_args()
    args.run_dir = prepare_run_dir(artifact_dir=args.artifact_dir, resume_dir=args.resume_dir)
    saved_config = config_for_save(vars(args), runtime_keys=RUNTIME_KEYS)
    seed_cursor = TrainingSeedCursor(args.seed_start, args.seed_stride)
    torch.manual_seed(args.seed_start)
    np.random.seed(args.seed_start % (1 << 32))
    device = torch.device(args.device)
    raw_model = create_model(args, device)
    teacher_model = None
    teacher_reward_std = 1.0
    teacher_scaler_state = None
    if _distillation_enabled(args):
        teacher_path = Path(args.distill_teacher_checkpoint)
        teacher_checkpoint = torch.load(teacher_path, map_location=device, weights_only=False)
        raw_teacher_config = teacher_checkpoint.get("config")
        if not isinstance(raw_teacher_config, dict):
            raw_teacher_config = json.loads((teacher_path.parent / "config.json").read_text())
        teacher_config = {**DEFAULT_CONFIG, "per_mu_reward_scale": False, **raw_teacher_config}
        teacher_model = create_model(argparse.Namespace(**teacher_config), device)
        teacher_model.load_state_dict(teacher_checkpoint["model"])
        teacher_model.eval().requires_grad_(False)
        teacher_scaler_state = teacher_checkpoint["extras"].get("reward_scaler")
        if args.distill_value_coef > 0:
            if args.reward_scale and args.per_mu_reward_scale:
                raise ValueError("value distillation does not support per-MU reward scaling")
            if teacher_config.get("reward_scale", True):
                if not isinstance(teacher_scaler_state, dict):
                    raise ValueError("teacher checkpoint has no reward scaler")
                if teacher_scaler_state.get("per_mu"):
                    raise ValueError("value distillation does not support per-MU reward scaling")
                teacher_reward_std = max(
                    math.sqrt(teacher_scaler_state["m2"] / max(teacher_scaler_state["count"], 1)),
                    teacher_scaler_state["epsilon"],
                )
    print(f"model parameters: {sum(p.numel() for p in raw_model.parameters()):,}")
    if args.init_checkpoint is not None:
        load_initial_model(args.init_checkpoint, model=raw_model, device=device)
    master_weights = FP32MasterWeights(raw_model)
    optimizer = build_optimizer(model=raw_model, master_weights=master_weights, config=vars(args))
    if (
        isinstance(optimizer, HybridModularOptimizer)
        and args.modula_initialize
        and args.resume_dir is None
        and args.init_checkpoint is None
    ):
        optimizer.initialize_modular_parameters()
        master_weights.copy_master_to_model()
    proximal_ewma = (
        ProximalPolicyEWMA(raw_model, master_weights.parameters, args.proximal_ewma_com)
        if args.proximal_ewma
        else None
    )
    scaler: RunningRewardScaler | PerMURewardScaler | None
    if not args.reward_scale:
        scaler = None
    elif args.per_mu_reward_scale:
        scaler = PerMURewardScaler()
    else:
        scaler = RunningRewardScaler()
    if isinstance(scaler, RunningRewardScaler) and teacher_scaler_state is not None:
        if not teacher_scaler_state.get("per_mu"):
            scaler.load_state_dict(teacher_scaler_state)
    elif isinstance(scaler, PerMURewardScaler) and teacher_scaler_state is not None:
        if teacher_scaler_state.get("per_mu"):
            scaler.load_state_dict(teacher_scaler_state)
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
        if proximal_ewma is not None:
            proximal_state = checkpoint.extras.get("proximal_policy_ewma")
            if not isinstance(proximal_state, dict):
                raise ValueError("checkpoint extras missing proximal_policy_ewma")
            proximal_ewma.load_state_dict(proximal_state)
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
        if args.lr_resume_warmup_steps > 0:
            if args.lr_resume_warmup_start_step is None:
                args.lr_resume_warmup_start_step = global_step
            if args.lr_resume_warmup_start_lr is None:
                legacy_defaults = {**DEFAULT_CONFIG, "lr_schedule": "cosine"}
                prev_args = argparse.Namespace(**(legacy_defaults | checkpoint.config))
                args.lr_resume_warmup_start_lr = _learning_rate(prev_args, global_step)
            saved_config = config_for_save(vars(args), runtime_keys=RUNTIME_KEYS)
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
        "compact_obs": True,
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
    proximal_model: nn.Module | None = None
    if proximal_ewma is not None:
        proximal_model = cast(
            nn.Module,
            torch.compile(proximal_ewma.model) if args.compile else proximal_ewma.model,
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
            "compact_obs": True,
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
        "proximal_forward_seconds": 0.0,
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
            teacher_behavior = global_step < args.distill_teacher_steps
            active_teacher = (
                None if args.distill_stop_after_teacher and not teacher_behavior else teacher_model
            )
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
                    teacher_model=active_teacher,
                    teacher_behavior=teacher_behavior,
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
                    teacher_model=active_teacher,
                    teacher_behavior=teacher_behavior,
                )
            current_reward_std = (
                max(math.sqrt(scaler.m2 / max(scaler.count, 1)), scaler.epsilon)
                if isinstance(scaler, RunningRewardScaler)
                else 1.0
            )
            teacher_value_scale = teacher_reward_std / current_reward_std
            current_value_distill_coef = (
                args.distill_value_coef if active_teacher is not None else 0.0
            )
            if args.distill_value_follow_policy_schedule:
                current_value_distill_coef *= _distill_schedule_factor(args, global_step)
            current_lr = _learning_rate(args, global_step)
            _set_optimizer_lr(optimizer, current_lr)
            current_entropy_coef = (
                entropy_controller.coef
                if entropy_controller is not None
                else _entropy_coef(args, global_step)
            )
            stats = update_model(
                model,
                raw_model,
                optimizer,
                rollout,
                args,
                device,
                master_weights,
                proximal_ewma,
                proximal_model,
                entropy_coef=current_entropy_coef,
                policy_model=policy_model,
                distill_coef=_distill_coefficient(args, global_step),
                distill_value_coef=current_value_distill_coef,
                teacher_value_scale=teacher_value_scale,
                distill_only=teacher_behavior,
                update_epochs=args.distill_epochs if teacher_behavior else None,
            )
            if not teacher_behavior and args.distill_epochs > 1 and active_teacher is not None:
                extra_stats = update_model(
                    model,
                    raw_model,
                    optimizer,
                    rollout,
                    args,
                    device,
                    master_weights,
                    proximal_ewma,
                    proximal_model,
                    entropy_coef=current_entropy_coef,
                    policy_model=policy_model,
                    distill_coef=_distill_coefficient(args, global_step),
                    distill_value_coef=current_value_distill_coef,
                    teacher_value_scale=teacher_value_scale,
                    distill_only=True,
                    update_epochs=args.distill_epochs - 1,
                )
                for key in ("forward_seconds", "backward_seconds", "proximal_forward_seconds"):
                    stats[key] += extra_stats[key]
                for key in (
                    "distill_kl",
                    "distill_value_loss",
                    "post_update_normalized_entropy",
                    "post_update_normalized_entropy_valid_count",
                ):
                    if key in extra_stats:
                        stats[key] = extra_stats[key]
            entropy_update = (
                entropy_controller.update(
                    stats["post_update_normalized_entropy"],
                    progress=_entropy_schedule_progress(args, global_step),
                )
                if not teacher_behavior
                and entropy_controller is not None
                and stats.get("post_update_normalized_entropy_valid_count", 0.0) > 0.0
                else None
            )
            timing_totals["forward_seconds"] += (
                rollout_timing["forward_seconds"] + stats["forward_seconds"]
            )
            timing_totals["critic_forward_seconds"] += rollout_timing["critic_forward_seconds"]
            timing_totals["backward_seconds"] += stats["backward_seconds"]
            timing_totals["proximal_forward_seconds"] += stats["proximal_forward_seconds"]
            timing_totals["env_step_seconds"] += rollout_timing["env_step_seconds"]
            global_step += args.num_envs * args.rollout_steps
            update += 1
            checkpoint_path = None
            phase_boundary = args.distill_teacher_steps > 0 and (
                global_step - args.num_envs * args.rollout_steps
                < args.distill_teacher_steps
                <= global_step
                or global_step - args.num_envs * args.rollout_steps >= args.distill_teacher_steps
                and global_step - 2 * args.num_envs * args.rollout_steps
                < args.distill_teacher_steps
            )
            if (
                update % args.checkpoint_interval_updates == 0
                or global_step >= stop_step
                or phase_boundary
            ):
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
                        "proximal_policy_ewma": (
                            None if proximal_ewma is None else proximal_ewma.state_dict()
                        ),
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
            metrics |= {
                "train/current_behavior_approx_kl": stats["current_behavior_approx_kl"],
            }
            ewma_metric_names = {
                "behavior_proximal_approx_kl": "train/behavior_proximal_approx_kl",
                "proximal_current_kl": "train/proximal_current_kl",
                "proximal_behavior_ratio_mean": "train/proximal_behavior_ratio_mean",
                "proximal_behavior_ratio_std": "train/proximal_behavior_ratio_std",
                "proximal_behavior_ratio_min": "train/proximal_behavior_ratio_min",
                "proximal_behavior_ratio_max": "train/proximal_behavior_ratio_max",
                "proximal_behavior_ratio_ess_fraction": (
                    "train/proximal_behavior_ratio_ess_fraction"
                ),
                "current_proximal_parameter_rms": "model/current_proximal_parameter_rms",
                "proximal_ewma_effective_com": "model/proximal_ewma_effective_com",
            }
            metrics |= {
                metric_name: stats[stat_name]
                for stat_name, metric_name in ewma_metric_names.items()
                if stat_name in stats
            }
            metrics["train/next_seed_start"] = seed_cursor.next_seed_start
            metrics["train/lr"] = current_lr
            metrics["train/distill_kl"] = stats["distill_kl"]
            metrics["train/distill_value_loss"] = stats["distill_value_loss"]
            metrics["train/distill_value_coef"] = current_value_distill_coef
            metrics["train/teacher_behavior"] = float(teacher_behavior)
            metrics["train/distill_coef"] = _distill_coefficient(
                args, global_step - args.num_envs * args.rollout_steps
            )
            metrics |= entropy_metrics(
                stats, entropy_coef=current_entropy_coef, entropy_update=entropy_update
            )
            if stats.get("post_update_normalized_entropy_valid_count", 0.0) > 0.0:
                metrics["train/post_update_normalized_entropy"] = stats[
                    "post_update_normalized_entropy"
                ]
            eval_suffix = ""
            if eval_envs is not None and (
                update % eval_interval == 0 or global_step >= stop_step or phase_boundary
            ):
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
                f"distill_kl={stats['distill_kl']:.5f} "
                f"distill_value_loss={stats['distill_value_loss']:.5f} "
                f"distill_coef={metrics['train/distill_coef']:.6f} "
                f"distill_value_coef={current_value_distill_coef:.6f} "
                f"teacher_behavior={int(teacher_behavior)} "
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
    parser.add_argument("--init-checkpoint", type=Path, default=argparse.SUPPRESS)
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
                "lr_resume_warmup_start_step",
            }:
                arg_type = int
            elif key in ENTROPY_FLOAT_OPTIONAL_KEYS or key in {
                "entropy_coef_end",
                "lr_resume_warmup_start_lr",
            }:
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
    init_checkpoint = cli.pop("init_checkpoint", None)
    if resume_dir is not None and init_checkpoint is not None:
        raise ValueError("resume_dir and init_checkpoint are mutually exclusive")
    defaults = (
        {
            **DEFAULT_CONFIG,
            "per_mu_reward_scale": False,
            "lr_schedule": "cosine",
            "grpo_mode": "std",
        }
        if resume_dir is not None
        else DEFAULT_CONFIG
    )
    config = resolve_config(
        defaults,
        cli_values=cli,
        config_path=config_path,
        resume_dir=resume_dir,
        allowed_resume_override_keys=RESUME_ALLOWED_OVERRIDE_KEYS,
        path_keys=("artifact_dir",),
    )
    config["resume_dir"] = resume_dir
    config["init_checkpoint"] = init_checkpoint
    config["stop_after_steps"] = stop_after_steps
    if stop_after_steps is not None and not 0 < stop_after_steps <= config["total_steps"]:
        raise ValueError("stop_after_steps must be positive and at most total_steps")
    if not isinstance(config["env_workers"], int) or config["env_workers"] < 0:
        raise ValueError("env_workers must be a non-negative integer")
    if config["model_channels"] % 4:
        raise ValueError("model_channels must be divisible by four")
    if config["model_critic_channels"] < 0 or config["model_critic_channels"] % 4:
        raise ValueError("model_critic_channels must be a non-negative multiple of four")
    if config["model_kernel_size"] <= 0 or config["model_kernel_size"] % 2 == 0:
        raise ValueError("model_kernel_size must be a positive odd integer")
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
    if not math.isfinite(config["proximal_ewma_com"]) or config["proximal_ewma_com"] <= 0.0:
        raise ValueError("proximal_ewma_com must be finite and positive")
    if config["lr_schedule"] not in VALID_LR_SCHEDULES:
        raise ValueError(
            f"lr_schedule must be one of {VALID_LR_SCHEDULES}, got {config['lr_schedule']!r}"
        )
    if not 0.0 < config["lr_warmup_fraction"] <= 1.0:
        raise ValueError("lr_warmup_fraction must be in (0, 1]")
    if not 0.0 <= config["lr_decay_fraction"] <= 1.0:
        raise ValueError("lr_decay_fraction must be in [0, 1]")
    if config["lr_decay_start_step"] is not None and not (
        0 <= config["lr_decay_start_step"] <= config["total_steps"]
    ):
        raise ValueError("lr_decay_start_step must be in [0, total_steps]")
    if (
        config["lr_schedule"] == "wsd"
        and config["lr_warmup"]
        and config["lr_decay_start_step"] is None
        and config["lr_warmup_fraction"] + config["lr_decay_fraction"] > 1.0
    ):
        raise ValueError("lr_warmup_fraction + lr_decay_fraction must be <= 1.0 for wsd")
    if config["lr_power_t0"] <= 0:
        raise ValueError("lr_power_t0 must be positive")
    if not math.isfinite(config["lr_power_exponent"]) or config["lr_power_exponent"] <= 0.0:
        raise ValueError("lr_power_exponent must be finite and positive")
    if not 0.0 < config["lr_min_ratio"] <= 1.0:
        raise ValueError("lr_min_ratio must be in (0, 1]")
    if config["lr_resume_warmup_steps"] < 0:
        raise ValueError("lr_resume_warmup_steps must be non-negative")
    if (
        config["lr_resume_warmup_start_step"] is not None
        and config["lr_resume_warmup_start_step"] < 0
    ):
        raise ValueError("lr_resume_warmup_start_step must be non-negative")
    if config["lr_resume_warmup_start_lr"] is not None and (
        not math.isfinite(config["lr_resume_warmup_start_lr"])
        or config["lr_resume_warmup_start_lr"] < 0.0
    ):
        raise ValueError("lr_resume_warmup_start_lr must be finite and non-negative")
    if not 0.0 <= config["entropy_schedule_start_fraction"] < 1.0:
        raise ValueError("entropy_schedule_start_fraction must be in [0, 1)")
    if not math.isfinite(config["distill_coef"]) or config["distill_coef"] < 0:
        raise ValueError("distill_coef must be finite and non-negative")
    if config["distill_decay_steps"] < 0:
        raise ValueError("distill_decay_steps must be non-negative")
    if config["distill_decay_start_steps"] < 0:
        raise ValueError("distill_decay_start_steps must be non-negative")
    if not 0.0 <= config["distill_schedule_floor"] <= 1.0:
        raise ValueError("distill_schedule_floor must be in [0, 1]")
    if config["distill_epochs"] < 1 or config["distill_teacher_steps"] < 0:
        raise ValueError("distill_epochs must be positive and distill_teacher_steps non-negative")
    if config["distill_stop_after_teacher"] and config["distill_teacher_steps"] <= 0:
        raise ValueError("distill_stop_after_teacher requires positive distill_teacher_steps")
    if not math.isfinite(config["distill_value_coef"]) or config["distill_value_coef"] < 0:
        raise ValueError("distill_value_coef must be finite and non-negative")
    if (config["distill_teacher_steps"] > 0 or config["distill_value_coef"] > 0) and config[
        "distill_teacher_checkpoint"
    ] is None:
        raise ValueError("distill_teacher_checkpoint is required for distillation")
    if config["distill_coef"] > 0 and config["distill_teacher_checkpoint"] is None:
        raise ValueError("distill_teacher_checkpoint is required for distillation")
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
    if config["grpo_mode"] not in VALID_GRPO_MODES:
        raise ValueError(
            f"grpo_mode must be one of {VALID_GRPO_MODES}, got {config['grpo_mode']!r}"
        )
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
