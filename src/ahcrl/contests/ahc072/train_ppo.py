"""PPO-EWMA trainer for the AHC072 cell-wise actor-critic."""

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, kl_divergence

from ahcrl.envs import RustVecEnv, cargo_server_command
from ahcrl.nn.modula import validate_modula_graph
from ahcrl.training import (
    FixedSeedEvaluation,
    FP32MasterWeights,
    HybridModularOptimizer,
    OptimizerLike,
    RolloutBuffer,
    RolloutFieldSpec,
    TrainingProgress,
    TrainingSeedCursor,
    WandbConfig,
    append_evaluation_record,
    build_evaluation_metrics,
    build_optimizer,
    build_standard_ppo_metrics,
    config_for_save,
    evaluate_fixed_seeds,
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
from ahcrl.training.checkpoint import LoadedTrainingCheckpoint
from ahcrl.training.ppo import policy_surrogate, tensor_range

from .encoder import ACTIONS_PER_SOURCE, COMPACT_ACTION_MASK_SIZE, MAX_BOARD_SIZE
from .evaluation_metrics import completion_metrics
from .model import (
    CNN_ARCHITECTURE,
    GRID_TOWER_ATTENTION_ARCHITECTURE,
    SUFFIX_DOT_ARCHITECTURE,
    SUFFIX_DOT_FUSION_ARCHITECTURE,
    TOWER_ATTENTION_ARCHITECTURE,
    PPOModel,
    compact_action_mask,
)
from .train_supervised import SUPERVISED_CHECKPOINT_FORMATS, load_policy_checkpoint

ROOT = Path(__file__).resolve().parents[4]
RL_TOOLS_MANIFEST = ROOT / "contests" / "ahc-072" / "rl-tools" / "Cargo.toml"
MODEL_DTYPE = torch.bfloat16
DEFAULT_CONFIG: dict[str, Any] = {
    "num_envs": 64,
    "env_workers": 0,
    "total_steps": 2_000_000,
    "rollout_steps": 128,
    "critic_warmup_updates": 0,
    "seed_start": 0,
    "seed_stride": 1,
    "fixed_n": None,
    "fixed_k": None,
    "fixed_rho": None,
    "fixed_beta": None,
    "max_operations": 100_000,
    "device": "auto",
    "compile": True,
    "lr": 3e-4,
    "optimizer": "modula",
    "weight_decay": 0.01,
    "modula_momentum": 0.95,
    "modula_nesterov": False,
    "modula_diagnostics_interval": 100,
    "modula_initialize": True,
    "modula_project": False,
    "modula_mass_allocation": True,
    "modula_target_kl": 0.03,
    "gamma": 0.995,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "epochs": 4,
    "minibatch_size": 1024,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "max_grad_norm": 0.5,
    "proximal_ewma": True,
    "proximal_ewma_com": 256.0,
    "reward_scale": True,
    "artifact_dir": ROOT / "contests/ahc-072/artifacts/ppo",
    "checkpoint_interval_updates": 20,
    # Print a one-line timing breakdown every N updates.  A positive value
    # also enables CUDA synchronization around the extra timing boundaries;
    # keep it at 0 for normal training to avoid profiling overhead.
    "timing_log_interval": 0,
    "eval_enabled": False,
    "eval_seed_start": 0,
    "eval_seed_num": 100,
    "eval_seed_stride": 1,
    "eval_temperature": 0.0,
    "eval_fixed_n": None,
    "eval_fixed_k": None,
    "eval_fixed_rho": None,
    "eval_fixed_beta": None,
    "eval_max_operations": 100_000,
    "model_architecture": CNN_ARCHITECTURE,
    "model_context": "none",
    "model_channels": 64,
    "model_blocks": 4,
    "model_attention_blocks": 2,
    "model_attention_heads": 4,
    "model_history_length": 0,
    "modula_history_separate_allocation": False,
    "wandb_enabled": False,
    "wandb_project": "ahcrl-meta",
    "wandb_entity": None,
    "wandb_name": None,
    "wandb_mode": "online",
    "wandb_tags": [],
}
RUNTIME_KEYS = {"run_dir", "resume_dir", "init_checkpoint"}
EVALUATION_CONFIG_KEYS = {
    "eval_enabled",
    "eval_seed_start",
    "eval_seed_num",
    "eval_seed_stride",
    "eval_temperature",
    "eval_fixed_n",
    "eval_fixed_k",
    "eval_fixed_rho",
    "eval_fixed_beta",
    "eval_max_operations",
}
RESUME_ALLOWED_OVERRIDE_KEYS = {
    "total_steps",
    "max_operations",
    "gamma",
    "epochs",
    "lr",
    "num_envs",
    "env_workers",
    "wandb_name",
    "timing_log_interval",
} | EVALUATION_CONFIG_KEYS
WANDB_CONFIG_KEYS = {
    "wandb_enabled",
    "wandb_project",
    "wandb_entity",
    "wandb_name",
    "wandb_mode",
    "wandb_tags",
}
OPTIONAL_INTEGER_CONFIG_KEYS = {"fixed_n", "fixed_k", "eval_fixed_n", "eval_fixed_k"}
OPTIONAL_FLOAT_CONFIG_KEYS = {"fixed_rho", "fixed_beta", "eval_fixed_rho", "eval_fixed_beta"}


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
        std = max((self.m2 / max(self.count, 1)) ** 0.5, self.epsilon)
        return rewards / std

    def state_dict(self) -> dict[str, float | int]:
        return {"epsilon": self.epsilon, "count": self.count, "mean": self.mean, "m2": self.m2}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.epsilon = float(state["epsilon"])
        self.count = int(state["count"])
        self.mean = float(state["mean"])
        self.m2 = float(state["m2"])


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
        torch._foreach_copy_(tuple(self.model_parameters), self.master_parameters)  # pyright: ignore[reportPrivateImportUsage]

    @torch.no_grad()
    def update(self, source_parameters: list[nn.Parameter]) -> None:
        if len(source_parameters) <= max(self.parameter_indices, default=-1):
            raise ValueError("proximal source parameter count mismatch")
        previous_weight = self.total_weight
        new_weight = 1.0 + self.decay * previous_weight
        previous_coefficient = self.decay * previous_weight / new_weight
        current_coefficient = 1.0 / new_weight
        current = [source_parameters[index].detach().float() for index in self.parameter_indices]
        torch._foreach_mul_(self.master_parameters, previous_coefficient)  # pyright: ignore[reportPrivateImportUsage]
        torch._foreach_add_(self.master_parameters, current, alpha=current_coefficient)  # pyright: ignore[reportPrivateImportUsage]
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
        architecture=args.model_architecture,
        channels=args.model_channels,
        spatial_blocks=args.model_blocks,
        attention_blocks=args.model_attention_blocks,
        attention_heads=args.model_attention_heads,
        history_length=args.model_history_length,
        context=args.model_context,
        board_size=MAX_BOARD_SIZE,
    ).to(device=device)
    if device.type == "cuda":
        model = model.to(dtype=MODEL_DTYPE)
    return model


OBSERVATION_KEYS = ("floor", "nests", "stacks", "action_mask")


def _model_forward(
    model: nn.Module,
    observations: tuple[torch.Tensor, ...],
    source_ids: torch.Tensor,
    history: torch.Tensor | None = None,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    if history is None:
        return model(*observations, source_ids)  # type: ignore[call-arg]
    return model(*observations, source_ids, history)  # type: ignore[call-arg]


def _model_source_logits(model: nn.Module, observations: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return model.source_logits(*observations)  # type: ignore[attr-defined, call-arg]


def _model_policy_logits(
    model: nn.Module, observations: tuple[torch.Tensor, ...], source_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    policy_logits = getattr(model, "policy_logits", None)
    if policy_logits is not None:
        return policy_logits(*observations, source_ids)
    return model(*observations, source_ids)  # type: ignore[call-arg]


def _proximal_policy_logits(
    model: nn.Module,
    observations: tuple[torch.Tensor, ...],
    source_ids: torch.Tensor,
    history: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if history is None:
        return model(*observations, source_ids)  # type: ignore[call-arg]
    return model(*observations, source_ids, history)  # type: ignore[call-arg]


def _model_value(model: nn.Module, observations: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return model.value_predictions(*observations)  # type: ignore[attr-defined, call-arg]


def _model_policy_logits_from_context(
    model: nn.Module,
    floor: torch.Tensor,
    source_ids: torch.Tensor,
    context: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    return model.policy_logits_from_context(  # type: ignore[attr-defined]
        floor, source_ids, context
    )


class _ModelMethod(nn.Module):
    """Expose a named model method through ``forward`` so torch.compile traces it."""

    def __init__(self, model: nn.Module, method_name: str) -> None:
        super().__init__()
        self.model = model
        self.method_name = method_name

    def forward(self, *inputs: Any) -> Any:
        method = getattr(self.model, self.method_name)
        return method(*inputs)


class _RolloutActor(nn.Module):
    """Trace both autoregressive heads and sampling in one inference graph."""

    def __init__(self, model: PPOModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, *observations: torch.Tensor) -> tuple[torch.Tensor, ...]:
        mask = observations[3].bool()
        context = self.model.actor_context(*observations)
        source_dist = _source_distribution(context[0], mask)
        source = source_dist.sample()
        logits = self.model.policy_logits_from_context(observations[0], source, context)
        distributions = _policy_distributions(logits, mask, source)
        action = source * ACTIONS_PER_SOURCE + distributions[1].sample()
        finite = torch.stack([torch.isfinite(part).all() for part in logits]).all()
        return (
            action,
            _action_logprob(distributions, action),
            source_dist.log_prob(source),
            finite,
            compact_action_mask(mask, source),
            mask.count_nonzero(),
        )


class _PPOInferenceMethods(nn.Module):
    """Compiled entry points for the split actor and critic inference calls."""

    def __init__(self, model: PPOModel, *, compile_model: bool) -> None:
        super().__init__()
        methods: dict[str, nn.Module] = {
            "sample_actions": _RolloutActor(model),
            "actor_context": _ModelMethod(model, "actor_context"),
            "policy_logits_from_context": _ModelMethod(model, "policy_logits_from_context"),
            "value_predictions": _ModelMethod(model, "value_predictions"),
        }
        if compile_model:
            for name, method in methods.items():
                if name in ("value_predictions", "sample_actions"):
                    compiled = torch.compile(method, mode="reduce-overhead")
                else:
                    compiled = torch.compile(method, options={"triton.cudagraphs": False})
                methods[name] = cast(nn.Module, compiled)
        self.methods = nn.ModuleDict(methods)

    def sample_actions(self, *observations: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.methods["sample_actions"](*observations)

    def actor_context(self, *observations: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.methods["actor_context"](*observations)

    def policy_logits_from_context(
        self, floor: torch.Tensor, source_ids: torch.Tensor, context: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.methods["policy_logits_from_context"](floor, source_ids, context)

    def value_predictions(self, *observations: torch.Tensor) -> torch.Tensor:
        return self.methods["value_predictions"](*observations)


def _first_nonfinite_model_output(
    logits: tuple[torch.Tensor, torch.Tensor], value: torch.Tensor
) -> str | None:
    if not all(bool(torch.isfinite(part).all().item()) for part in logits):
        return "policy logits"
    if not bool(torch.isfinite(value).all().item()):
        return "value output"
    return None


def _policy_distributions(
    logits: tuple[torch.Tensor, torch.Tensor], mask: torch.Tensor, source_ids: torch.Tensor
) -> tuple[Categorical, Categorical]:
    board_area = MAX_BOARD_SIZE * MAX_BOARD_SIZE
    if mask.shape[-1] == COMPACT_ACTION_MASK_SIZE:
        source_mask = mask[:, :board_area].bool()
        selected_mask = mask[:, 2 * board_area :].bool()
    else:
        conditional_mask = mask.reshape(-1, board_area, ACTIONS_PER_SOURCE).bool()
        source_mask = conditional_mask.any(dim=-1)
        selected_mask = conditional_mask.gather(
            1, source_ids[:, None, None].expand(-1, 1, ACTIONS_PER_SOURCE)
        ).squeeze(1)
    source_dist = Categorical(
        logits=logits[0].float().masked_fill(~source_mask, -1e9), validate_args=False
    )
    conditional_dist = Categorical(
        logits=logits[1].float().masked_fill(~selected_mask, -1e9), validate_args=False
    )
    return source_dist, conditional_dist


def _source_distribution(logits: torch.Tensor, mask: torch.Tensor) -> Categorical:
    # torch.any preserves uint8 for byte inputs; masked_fill requires bool.
    source_mask = (
        mask.reshape(-1, MAX_BOARD_SIZE * MAX_BOARD_SIZE, ACTIONS_PER_SOURCE).any(-1).bool()
    )
    return Categorical(logits=logits.float().masked_fill(~source_mask, -1e9), validate_args=False)


def _action_logprob(
    distributions: tuple[Categorical, Categorical], actions: torch.Tensor
) -> torch.Tensor:
    source = torch.div(actions, ACTIONS_PER_SOURCE, rounding_mode="floor")
    parameter = actions.remainder(ACTIONS_PER_SOURCE)
    source_dist, conditional_dist = distributions
    return source_dist.log_prob(source) + conditional_dist.log_prob(parameter)


def _policy_entropy(
    distributions: tuple[Categorical, Categorical],
    source_ids: torch.Tensor | None = None,
    behavior_source_logprobs: torch.Tensor | None = None,
) -> torch.Tensor:
    source_dist, conditional_dist = distributions
    conditional_entropy = conditional_dist.entropy()
    if source_ids is not None and behavior_source_logprobs is not None:
        # Importance sampling gives the exact policy entropy in expectation
        # without evaluating conditional heads at every source.
        weight = (source_dist.log_prob(source_ids) - behavior_source_logprobs).exp()
        conditional_entropy = weight * conditional_entropy
    return source_dist.entropy() + conditional_entropy


def _policy_kl(
    reference: tuple[Categorical, Categorical],
    current: tuple[Categorical, Categorical],
    source_ids: torch.Tensor,
    behavior_source_logprobs: torch.Tensor,
) -> torch.Tensor:
    weight = (reference[0].log_prob(source_ids) - behavior_source_logprobs).exp()
    return kl_divergence(reference[0], current[0]) + weight * kl_divergence(
        reference[1], current[1]
    )


def _first_nonfinite_gradient(model: nn.Module) -> str | None:
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all().item()):
            return name
    return None


def _synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _to_model_tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    tensor = torch.from_numpy(array).to(device=device)
    if device.type == "cpu":
        tensor = tensor.clone()
    if array.dtype in (np.uint8, np.bool_):
        return tensor.to(dtype=torch.uint8)
    return tensor.to(dtype=MODEL_DTYPE if device.type == "cuda" else torch.float32)


def _observation_tensors(
    obs: dict[str, np.ndarray], device: torch.device
) -> tuple[torch.Tensor, ...]:
    return tuple(_to_model_tensor(obs[key], device) for key in OBSERVATION_KEYS)


def _advance_action_history(
    history: torch.Tensor, actions: torch.Tensor, done: torch.Tensor
) -> None:
    """Store newest actions first, then clear slots that started new episodes."""
    history[:, 1:] = history[:, :-1].clone()
    history[:, 0] = actions.to(device=history.device, dtype=history.dtype)
    history[done.to(device=history.device, dtype=torch.bool)] = -1


def _flatten_observations(
    stored: dict[str, torch.Tensor],
    *,
    keys: tuple[str, ...] = OBSERVATION_KEYS,
) -> tuple[torch.Tensor, ...]:
    tensors = []
    for key in keys:
        value = stored[key] if key in stored else stored[f"obs_{key}"]
        tensors.append(value.flatten(0, 1))
    return tuple(tensors)


def _evaluation_generator_seed(seed: int) -> int:
    """環境 seed と独立した、再現可能な推論 RNG seed を返す。"""
    value = (seed + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
    return (value ^ (value >> 31)) & ((1 << 64) - 1)


def evaluate_policy(
    model: nn.Module,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, float | int], FixedSeedEvaluation]:
    """現在の方策を固定 seed 集合で評価し、W&B メトリクスも返す。"""
    generators: dict[int, torch.Generator] = {}
    histories: dict[int, torch.Tensor] = {}

    def make_env(num_envs: int, seed_start: int, seed_stride: int) -> RustVecEnv:
        return RustVecEnv(
            cargo_server_command(RL_TOOLS_MANIFEST),
            num_envs,
            config={
                "fixed_n": args.eval_fixed_n,
                "fixed_k": args.eval_fixed_k,
                "fixed_rho": args.eval_fixed_rho,
                "fixed_beta": args.eval_fixed_beta,
                "max_operations": args.eval_max_operations,
            },
            workers=args.env_workers,
            seed_start=seed_start,
            seed_stride=seed_stride,
            cwd=ROOT,
        )

    def select_actions(
        obs: dict[str, np.ndarray], active: np.ndarray, seeds: np.ndarray
    ) -> np.ndarray:
        encoded = _observation_tensors(obs, device)
        mask = encoded[-1].bool()
        history = None
        history_length = getattr(args, "model_history_length", 0)
        if history_length:
            history = torch.stack(
                [
                    histories.setdefault(
                        int(seed), torch.full((history_length,), -1, dtype=torch.int32)
                    )
                    for seed in seeds
                ]
            ).to(device)
        with torch.inference_mode():
            context = model.actor_context(*(encoded + (() if history is None else (history,))))  # type: ignore[attr-defined]
            source_logits = context[0]
            if not bool(torch.isfinite(source_logits).all().item()):
                raise FloatingPointError("non-finite source logits during evaluation")
            source_dist = _source_distribution(source_logits, mask)
            if args.eval_temperature == 0.0:
                source = source_dist.logits.argmax(dim=1)
            else:
                source = torch.zeros(len(seeds), dtype=torch.long, device=device)
                for index in np.flatnonzero(active):
                    seed = int(seeds[index])
                    generator = generators.get(seed)
                    if generator is None:
                        generator = torch.Generator(device=device).manual_seed(
                            _evaluation_generator_seed(seed)
                        )
                        generators[seed] = generator
                    source[index] = torch.multinomial(
                        torch.softmax(source_dist.logits[index] / args.eval_temperature, dim=0),
                        1,
                        generator=generator,
                    ).squeeze(0)
            logits = _model_policy_logits_from_context(model, encoded[0], source, context)
            if not all(bool(torch.isfinite(part).all().item()) for part in logits):
                raise FloatingPointError("non-finite policy logits during evaluation")
            conditional_dist = _policy_distributions(logits, mask, source)[1]
            if args.eval_temperature == 0.0:
                parameter = conditional_dist.logits.argmax(dim=1)
            else:
                parameter = torch.zeros(len(seeds), dtype=torch.long, device=device)
                for index in np.flatnonzero(active):
                    parameter[index] = torch.multinomial(
                        torch.softmax(
                            conditional_dist.logits[index] / args.eval_temperature, dim=0
                        ),
                        1,
                        generator=generators[int(seeds[index])],
                    ).squeeze(0)
            actions = source * ACTIONS_PER_SOURCE + parameter
        if history is not None:
            updated = history.cpu()
            _advance_action_history(
                updated,
                actions.cpu(),
                torch.from_numpy(~active),
            )
            for index in np.flatnonzero(active):
                histories[int(seeds[index])] = updated[index].clone()
        return actions.cpu().numpy()

    was_training = model.training
    model.eval()
    try:
        result = evaluate_fixed_seeds(
            make_env=make_env,
            action_selector=select_actions,
            seed_start=args.eval_seed_start,
            seed_num=args.eval_seed_num,
            seed_stride=args.eval_seed_stride,
            num_envs=args.num_envs,
            collect_visualizer_data=True,
        )
    finally:
        model.train(was_training)
    metrics = build_evaluation_metrics(result, temperature=args.eval_temperature)
    metrics.update(completion_metrics(result))
    return metrics, result


def collect_rollout(
    model: nn.Module,
    env: RustVecEnv,
    obs: dict[str, np.ndarray],
    args: argparse.Namespace,
    device: torch.device,
    reward_scaler: RunningRewardScaler | None,
    *,
    seed_cursor: TrainingSeedCursor,
    rollout_buffer: RolloutBuffer | None = None,
    history_state: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, np.ndarray], dict[str, float]]:
    if rollout_buffer is None:
        model_device = device if device.type == "cuda" else torch.device("cpu")
        model_dtype = MODEL_DTYPE if device.type == "cuda" else torch.float32
        observation_specs = {
            key: RolloutFieldSpec(
                tuple(obs[key].shape[1:]),
                torch.uint8 if obs[key].dtype == np.uint8 else model_dtype,
                torch.device("cpu") if obs[key].dtype == np.uint8 else model_device,
            )
            for key in OBSERVATION_KEYS
        }
        observation_specs.pop("action_mask")
        rollout_buffer = RolloutBuffer(
            args.rollout_steps,
            args.num_envs,
            {
                **{f"obs_{key}": spec for key, spec in observation_specs.items()},
                "actions": RolloutFieldSpec((), torch.int64, torch.device("cpu")),
                "logprobs": RolloutFieldSpec((), torch.float32, torch.device("cpu")),
                "source_logprobs": RolloutFieldSpec((), torch.float32, torch.device("cpu")),
                "rewards": RolloutFieldSpec((), torch.float32, torch.device("cpu")),
                "dones": RolloutFieldSpec((), torch.float32, torch.device("cpu")),
                "scores": RolloutFieldSpec((), torch.int64, torch.device("cpu")),
                "masks": RolloutFieldSpec(
                    (COMPACT_ACTION_MASK_SIZE,), torch.uint8, torch.device("cpu")
                ),
                **(
                    {
                        "history": RolloutFieldSpec(
                            (args.model_history_length,), torch.int32, torch.device("cpu")
                        )
                    }
                    if history_state is not None
                    else {}
                ),
            },
        )
    rollout_buffer.reset()
    profile_timing = args.timing_log_interval > 0
    valid_action_count = 0
    forward_seconds = 0.0
    observation_seconds = 0.0
    rollout_store_seconds = 0.0
    critic_forward_seconds = 0.0
    critic_next_forward_seconds = 0.0
    critic_batch_forward_seconds = 0.0
    env_step_seconds = 0.0
    gae_seconds = 0.0
    rollout_started = time.perf_counter()
    for step in range(args.rollout_steps):
        observation_started = time.perf_counter()
        encoded = _observation_tensors(obs, device)
        mask = encoded[-1].bool()
        if profile_timing:
            _synchronize_device(device)
        observation_seconds += time.perf_counter() - observation_started
        if profile_timing:
            _synchronize_device(device)
        forward_started = time.perf_counter()
        with torch.inference_mode():
            history = None if history_state is None else history_state.to(device)
            inputs = encoded + (() if history is None else (history,))
            if isinstance(model, _PPOInferenceMethods):
                if args.compile and device.type == "cuda":
                    torch.compiler.cudagraph_mark_step_begin()
                action, logprob, source_logprob, finite, compact_mask, legal_count = (
                    model.sample_actions(*inputs)
                )
                sampling_checks = torch.stack((finite.long(), legal_count)).cpu().tolist()
                valid_action_count += int(sampling_checks[1])
                if not bool(sampling_checks[0]):
                    raise FloatingPointError("non-finite actor output during rollout")
            else:
                context = model.actor_context(*(encoded + (() if history is None else (history,))))  # type: ignore[attr-defined]
                source_logits = context[0]
                if not bool(torch.isfinite(source_logits).all().item()):
                    raise FloatingPointError("non-finite source logits during rollout")
                source_dist = _source_distribution(source_logits, mask)
                source = source_dist.sample()
                logits = _model_policy_logits_from_context(model, encoded[0], source, context)
                if not all(bool(torch.isfinite(part).all().item()) for part in logits):
                    raise FloatingPointError(
                        "non-finite actor output during rollout; "
                        "the model weights became non-finite"
                    )
                distributions = _policy_distributions(logits, mask, source)
                parameter = distributions[1].sample()
                action = source * ACTIONS_PER_SOURCE + parameter
                logprob = _action_logprob(distributions, action)
                source_logprob = source_dist.log_prob(source)
                compact_mask = compact_action_mask(mask, source)
                valid_action_count += int(mask.count_nonzero().item())
        if profile_timing:
            _synchronize_device(device)
        forward_seconds += time.perf_counter() - forward_started
        # Rust reuses its observation arrays on step(). Snapshot byte fields
        # before stepping, rather than copying the GPU inputs back to the CPU.
        stored_observations = {
            f"obs_{key}": torch.from_numpy(obs[key].copy())
            if rollout_buffer.fields[f"obs_{key}"].device.type == "cpu"
            and obs[key].dtype == np.uint8
            else encoded[index]
            for index, key in enumerate(OBSERVATION_KEYS[:-1])
        }
        env_step_started = time.perf_counter()
        action_cpu = action.cpu()
        result = env.step(action_cpu.numpy())
        env_step_seconds += time.perf_counter() - env_step_started
        store_started = time.perf_counter()
        stored_logprobs = torch.stack((logprob.float(), source_logprob.float())).cpu()
        rollout_buffer.store(
            step,
            **stored_observations,
            actions=action_cpu,
            logprobs=stored_logprobs[0],
            source_logprobs=stored_logprobs[1],
            rewards=torch.from_numpy(result.reward.copy()),
            dones=torch.from_numpy(result.done.astype(np.float32)),
            scores=torch.from_numpy(result.score.copy()),
            masks=compact_mask.cpu()
            if rollout_buffer.fields["masks"].shape == (COMPACT_ACTION_MASK_SIZE,)
            else mask.cpu(),
            **({"history": history_state} if history_state is not None else {}),
        )
        if history_state is not None:
            _advance_action_history(history_state, action_cpu, torch.from_numpy(result.done))
        obs = result.obs
        if result.done.any():
            obs = env.reset_done(
                result.done,
                seed_cursor.allocate_block(args.num_envs),
                args.seed_stride,
            )
        rollout_store_seconds += time.perf_counter() - store_started

    observation_started = time.perf_counter()
    next_encoded = _observation_tensors(obs, device)
    if profile_timing:
        _synchronize_device(device)
    observation_seconds += time.perf_counter() - observation_started
    critic_started = time.perf_counter()
    with torch.inference_mode():
        next_value = _model_value(model, next_encoded).float().cpu()
    if profile_timing:
        _synchronize_device(device)
    critic_elapsed = time.perf_counter() - critic_started
    critic_forward_seconds += critic_elapsed
    critic_next_forward_seconds += critic_elapsed
    stored = rollout_buffer.as_dict()
    flat_observations = _flatten_observations(stored, keys=OBSERVATION_KEYS[:-1])
    flat_masks = stored["masks"].flatten(0, 1)
    batch_size = min(max(int(args.minibatch_size), 1), flat_observations[0].shape[0])
    values = torch.empty(flat_observations[0].shape[0], device=device, dtype=torch.float32)
    for start in range(0, flat_observations[0].shape[0], batch_size):
        index = slice(start, start + batch_size)
        if profile_timing:
            _synchronize_device(device)
        critic_started = time.perf_counter()
        with torch.inference_mode():
            value = _model_value(
                model,
                tuple(item[index].to(device) for item in flat_observations)
                + (flat_masks[index].to(device),),
            )
            values[index].copy_(value.float())
        if profile_timing:
            _synchronize_device(device)
        critic_elapsed = time.perf_counter() - critic_started
        critic_forward_seconds += critic_elapsed
        critic_batch_forward_seconds += critic_elapsed
    if not bool(torch.isfinite(values).all().item()):
        raise FloatingPointError("non-finite critic output after rollout")
    stored["values"] = values.cpu().reshape(args.rollout_steps, args.num_envs)
    gae_started = time.perf_counter()
    raw_rewards = stored["rewards"]
    scaled_rewards = reward_scaler.scale(raw_rewards) if reward_scaler is not None else raw_rewards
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
    gae_seconds += time.perf_counter() - gae_started
    rollout_total_seconds = time.perf_counter() - rollout_started
    return (
        {
            **stored,
            "rewards": raw_rewards,
            "scaled_rewards": scaled_rewards,
            "dones": stacked_dones,
            "values": stacked_values,
            "advantages": advantages,
            "returns": advantages + stacked_values,
            "valid_action_fraction": torch.tensor(
                valid_action_count
                / (args.rollout_steps * args.num_envs * obs["action_mask"].shape[-1]),
                dtype=torch.float64,
            ),
        },
        obs,
        {
            "forward_seconds": forward_seconds,
            "observation_seconds": observation_seconds,
            "rollout_store_seconds": rollout_store_seconds,
            "critic_forward_seconds": critic_forward_seconds,
            "critic_next_forward_seconds": critic_next_forward_seconds,
            "critic_batch_forward_seconds": critic_batch_forward_seconds,
            "env_step_seconds": env_step_seconds,
            "gae_seconds": gae_seconds,
            "rollout_total_seconds": rollout_total_seconds,
        },
    )


def update_critic(
    model: PPOModel,
    optimizer: OptimizerLike,
    rollout: dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
    master_weights: FP32MasterWeights | None,
) -> dict[str, float]:
    """Fit only the independent critic; leave actor gradients and state absent."""
    started = time.perf_counter()
    observations = _flatten_observations(rollout, keys=OBSERVATION_KEYS[:-1])
    masks = rollout["masks"].flatten(0, 1)
    returns = rollout["returns"].flatten()
    batch_size = returns.numel()
    timings = dict.fromkeys(
        (
            "forward_seconds",
            "model_forward_seconds",
            "loss_seconds",
            "minibatch_prepare_seconds",
            "backward_seconds",
            "grad_prepare_seconds",
            "optimizer_step_seconds",
            "parameter_sync_seconds",
            "proximal_forward_seconds",
        ),
        0.0,
    )
    losses = []
    grad_norm = value_max_abs = 0.0
    for _ in range(args.epochs):
        permutation = torch.randperm(batch_size)
        for start in range(0, batch_size, args.minibatch_size):
            index = permutation[start : start + args.minibatch_size]
            if args.timing_log_interval > 0:
                _synchronize_device(device)
            tick = time.perf_counter()
            inputs = tuple(item[index].to(device) for item in observations) + (
                masks[index].to(device=device, dtype=torch.uint8),
            )
            target = returns[index].to(device)
            timings["minibatch_prepare_seconds"] += time.perf_counter() - tick
            tick = time.perf_counter()
            value = _model_value(model, inputs).float()
            if not bool(torch.isfinite(value).all().item()):
                raise FloatingPointError("non-finite critic output during warmup")
            value_max_abs = max(value_max_abs, float(value.detach().abs().max().item()))
            timings["model_forward_seconds"] += time.perf_counter() - tick
            tick = time.perf_counter()
            value_loss = 0.5 * (value - target).square().mean()
            loss = args.value_coef * value_loss
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("non-finite critic warmup loss")
            timings["loss_seconds"] += time.perf_counter() - tick
            model.zero_grad(set_to_none=True)
            tick = time.perf_counter()
            loss.backward()
            if args.timing_log_interval > 0:
                _synchronize_device(device)
            timings["backward_seconds"] += time.perf_counter() - tick
            tick = time.perf_counter()
            if master_weights is not None:
                master_weights.copy_gradients_from_model()
            if isinstance(optimizer, HybridModularOptimizer):
                if master_weights is None:
                    raise ValueError("Modula optimizer requires fp32 master weights")
                grad_norm = optimizer.validate_gradients()
            else:
                parameters = (
                    model.parameters() if master_weights is None else master_weights.parameters
                )
                grad_norm = float(
                    nn.utils.clip_grad_norm_(
                        parameters, args.max_grad_norm, error_if_nonfinite=True
                    )
                )
            timings["grad_prepare_seconds"] += time.perf_counter() - tick
            tick = time.perf_counter()
            optimizer.step()
            if args.timing_log_interval > 0:
                _synchronize_device(device)
            timings["optimizer_step_seconds"] += time.perf_counter() - tick
            tick = time.perf_counter()
            if master_weights is not None:
                master_weights.copy_master_to_model()
            timings["parameter_sync_seconds"] += time.perf_counter() - tick
            losses.append(float(value_loss.detach().item()))
    mean_loss = sum(losses) / max(len(losses), 1)
    timings["forward_seconds"] = sum(
        timings[key]
        for key in ("minibatch_prepare_seconds", "model_forward_seconds", "loss_seconds")
    )
    return {
        **timings,
        "policy_loss": 0.0,
        "entropy": 0.0,
        "clip_frac": 0.0,
        "weighted_policy_loss": 0.0,
        "entropy_loss": 0.0,
        "value_loss": mean_loss,
        "weighted_value_loss": args.value_coef * mean_loss,
        "total_loss": args.value_coef * mean_loss,
        "grad_norm": grad_norm,
        "update_total_seconds": time.perf_counter() - started,
        "current_behavior_approx_kl": 0.0,
        "max_abs_log_ratio": 0.0,
        "trust_region_stop_count": 0.0,
        "logits_max_abs": 0.0,
        "value_max_abs": value_max_abs,
        "minibatch_count": float(len(losses)),
        "training_epochs": float(args.epochs),
        **optimizer_metrics(optimizer),
    }


def update_model(
    model: nn.Module,
    raw_model: PPOModel,
    optimizer: OptimizerLike,
    rollout: dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
    master_weights: FP32MasterWeights | None = None,
    proximal_ewma: ProximalPolicyEWMA | None = None,
    proximal_model: nn.Module | None = None,
    *,
    critic_only: bool = False,
) -> dict[str, float]:
    if critic_only:
        return update_critic(raw_model, optimizer, rollout, args, device, master_weights)
    update_started = time.perf_counter()
    profile_timing = args.timing_log_interval > 0
    if (proximal_ewma is None) != (proximal_model is None):
        raise ValueError("proximal EWMA state and model must be provided together")
    observations = _flatten_observations(rollout, keys=OBSERVATION_KEYS[:-1])
    actions = rollout["actions"].flatten()
    old_logprobs = rollout["logprobs"].flatten()
    behavior_source_logprobs = rollout["source_logprobs"].flatten()
    advantages = rollout["advantages"].flatten()
    returns = rollout["returns"].flatten()
    masks = rollout["masks"].flatten(0, 1)
    histories = rollout["history"].flatten(0, 1) if "history" in rollout else None
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    batch_size = observations[0].shape[0]
    minibatch_size = min(args.minibatch_size, batch_size)
    totals = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": 0.0,
        "clip_frac": 0.0,
        "weighted_policy_loss": 0.0,
        "weighted_value_loss": 0.0,
        "entropy_loss": 0.0,
        "total_loss": 0.0,
    }
    count = 0
    grad_norm = 0.0
    forward_seconds = 0.0
    model_forward_seconds = 0.0
    loss_seconds = 0.0
    minibatch_prepare_seconds = 0.0
    backward_seconds = 0.0
    grad_prepare_seconds = 0.0
    optimizer_step_seconds = 0.0
    parameter_sync_seconds = 0.0
    proximal_forward_seconds = 0.0
    current_behavior_approx_kl_total = 0.0
    current_behavior_approx_kl_count = 0
    behavior_proximal_approx_kl_total = 0.0
    proximal_current_kl_total = 0.0
    proximal_behavior_ratio_sum = 0.0
    proximal_behavior_ratio_square_sum = 0.0
    proximal_behavior_ratio_min = float("inf")
    proximal_behavior_ratio_max = float("-inf")
    proximal_behavior_ratio_count = 0
    metric_batches: list[torch.Tensor] = []
    max_abs_log_ratio = 0.0
    logits_max_abs = 0.0
    value_max_abs = 0.0
    trust_region_stop_count = 0
    trust_region_stopped = False
    modula_trust_region = isinstance(optimizer, HybridModularOptimizer)
    for _ in range(args.epochs):
        permutation = torch.randperm(batch_size)
        for start in range(0, batch_size, minibatch_size):
            index = permutation[start : start + minibatch_size]
            if profile_timing:
                _synchronize_device(device)
            minibatch_prepare_started = time.perf_counter()
            mask_batch = masks[index].to(device)
            observation_batch = tuple(item[index].to(device) for item in observations) + (
                mask_batch.to(dtype=torch.uint8),
            )
            action_batch = actions[index].to(device)
            old_logprob_batch = old_logprobs[index].to(device)
            behavior_source_logprob_batch = behavior_source_logprobs[index].to(device)
            advantage_batch = advantages[index].to(device)
            return_batch = returns[index].to(device)
            minibatch_prepare_elapsed = time.perf_counter() - minibatch_prepare_started
            minibatch_prepare_seconds += minibatch_prepare_elapsed
            if profile_timing:
                _synchronize_device(device)
            model_forward_started = time.perf_counter()
            if args.compile and device.type == "cuda":
                # The previous minibatch has completed backward and all of its
                # logged metrics own detached storage. Start a fresh graph step.
                torch.compiler.cudagraph_mark_step_begin()
            source_ids = torch.div(action_batch, ACTIONS_PER_SOURCE, rounding_mode="floor")
            history_batch = None if histories is None else histories[index].to(device)
            logits, value = _model_forward(model, observation_batch, source_ids, history_batch)
            if profile_timing:
                _synchronize_device(device)
            model_forward_elapsed = time.perf_counter() - model_forward_started
            model_forward_seconds += model_forward_elapsed
            loss_started = time.perf_counter()
            output_metrics = (
                torch.stack(
                    (
                        logits[0].float().abs().max(),
                        logits[1].float().abs().max(),
                        value.float().abs().max(),
                        torch.isfinite(logits[0]).all().float(),
                        torch.isfinite(logits[1]).all().float(),
                        torch.isfinite(value).all().float(),
                    )
                )
                .cpu()
                .tolist()
            )
            logits_max_abs = max(logits_max_abs, output_metrics[0], output_metrics[1])
            value_max_abs = max(value_max_abs, output_metrics[2])
            if not all(output_metrics[3:]):
                raise FloatingPointError(
                    "non-finite PPO model output before distribution: "
                    f"source=({tensor_range(logits[0])}) "
                    f"conditional=({tensor_range(logits[1])}) value=({tensor_range(value)})"
                )
            distributions = _policy_distributions(logits, mask_batch, source_ids)
            new_logprob = _action_logprob(distributions, action_batch)
            proximal_logprob = None
            proximal_distributions = None
            if proximal_model is not None:
                if profile_timing:
                    _synchronize_device(device)
                proximal_forward_started = time.perf_counter()
                with torch.inference_mode():
                    proximal_logits = _proximal_policy_logits(
                        proximal_model, observation_batch, source_ids, history_batch
                    )
                    if not all(bool(torch.isfinite(part).all().item()) for part in proximal_logits):
                        raise FloatingPointError("non-finite proximal policy logits")
                    proximal_distributions = _policy_distributions(
                        proximal_logits, mask_batch, source_ids
                    )
                    proximal_logprob = _action_logprob(proximal_distributions, action_batch)
                if profile_timing:
                    _synchronize_device(device)
                proximal_forward_seconds += time.perf_counter() - proximal_forward_started
            policy = policy_surrogate(
                new_logprob=new_logprob,
                behavior_logprob=old_logprob_batch,
                advantages=advantage_batch,
                clip=args.clip,
                proximal_logprob=proximal_logprob,
                max_abs_log_ratio=20.0 if modula_trust_region else None,
                target_kl=args.modula_target_kl if modula_trust_region else None,
            )
            if policy.stop_reason is not None:
                max_abs_log_ratio = max(max_abs_log_ratio, float(policy.max_abs_log_ratio.item()))
                if policy.current_behavior_approx_kl is not None:
                    current_behavior_approx_kl_total += float(
                        policy.current_behavior_approx_kl.item()
                    )
                    current_behavior_approx_kl_count += 1
                trust_region_stop_count += 1
                trust_region_stopped = True
                break
            assert policy.loss is not None
            assert policy.clipping_ratio is not None
            assert policy.current_behavior_ratio is not None
            assert policy.proximal_behavior_ratio is not None
            policy_loss = policy.loss
            value_loss = 0.5 * (value.float() - return_batch).square().mean()
            entropy = _policy_entropy(
                distributions, source_ids, behavior_source_logprob_batch
            ).mean()
            weighted_policy_loss = policy_loss
            weighted_value_loss = args.value_coef * value_loss
            entropy_loss = -args.entropy_coef * entropy
            loss = weighted_policy_loss + weighted_value_loss + entropy_loss
            if profile_timing:
                _synchronize_device(device)
            loss_elapsed = time.perf_counter() - loss_started
            loss_seconds += loss_elapsed
            forward_seconds += minibatch_prepare_elapsed + model_forward_elapsed + loss_elapsed
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(
                    "non-finite PPO loss before backward: "
                    f"policy_loss={policy_loss.item()} value_loss={value_loss.item()} "
                    f"entropy={entropy.item()} "
                    f"log_ratio_min={policy.current_behavior_log_ratio.min().item()} "
                    f"log_ratio_max={policy.current_behavior_log_ratio.max().item()} "
                    f"source=({tensor_range(logits[0])}) "
                    f"conditional=({tensor_range(logits[1])}) value=({tensor_range(value)})"
                )
            # Master gradients are overwritten after backward. Retain their
            # storage so the Modula CUDA graph can read the same addresses.
            raw_model.zero_grad(set_to_none=True)
            if profile_timing:
                _synchronize_device(device)
            backward_started = time.perf_counter()
            loss.backward()
            if profile_timing:
                _synchronize_device(device)
            backward_seconds += time.perf_counter() - backward_started
            grad_prepare_started = time.perf_counter()
            if isinstance(optimizer, HybridModularOptimizer):
                if master_weights is None:
                    raise ValueError("Modula optimizer requires fp32 master weights")
                master_weights.copy_gradients_from_model()
                grad_norm = optimizer.validate_gradients()
            elif master_weights is None:
                try:
                    grad_norm = float(
                        nn.utils.clip_grad_norm_(
                            raw_model.parameters(),
                            args.max_grad_norm,
                            error_if_nonfinite=True,
                        )
                    )
                except RuntimeError as error:
                    bad_gradient = _first_nonfinite_gradient(raw_model) or "unknown"
                    raise FloatingPointError(
                        f"non-finite model gradient before optimizer.step: {bad_gradient}"
                    ) from error
            else:
                master_weights.copy_gradients_from_model()
                try:
                    grad_norm = float(
                        nn.utils.clip_grad_norm_(
                            master_weights.parameters,
                            args.max_grad_norm,
                            error_if_nonfinite=True,
                        )
                    )
                except RuntimeError as error:
                    bad_gradient = master_weights.first_nonfinite_gradient()
                    model_gradient = _first_nonfinite_gradient(raw_model)
                    raise FloatingPointError(
                        "non-finite gradient before optimizer.step: "
                        f"master_parameter_index={bad_gradient} model_parameter={model_gradient}"
                    ) from error
            if profile_timing:
                _synchronize_device(device)
            grad_prepare_seconds += time.perf_counter() - grad_prepare_started
            if profile_timing:
                _synchronize_device(device)
            optimizer_started = time.perf_counter()
            optimizer.step()
            if profile_timing:
                _synchronize_device(device)
            optimizer_step_seconds += time.perf_counter() - optimizer_started
            if profile_timing:
                _synchronize_device(device)
            parameter_sync_started = time.perf_counter()
            if master_weights is not None:
                master_weights.copy_master_to_model()
                if proximal_ewma is not None:
                    proximal_ewma.update(master_weights.parameters)
            elif proximal_ewma is not None:
                proximal_ewma.update(
                    [parameter for parameter in raw_model.parameters() if parameter.requires_grad]
                )
            if profile_timing:
                _synchronize_device(device)
            parameter_sync_seconds += time.perf_counter() - parameter_sync_started
            clipping_ratio = policy.clipping_ratio
            assert policy.current_behavior_approx_kl is not None
            metric_batches.append(
                torch.stack(
                    (
                        policy_loss.detach(),
                        value_loss.detach(),
                        entropy.detach(),
                        (clipping_ratio.sub(1.0).abs() > args.clip).float().mean(),
                        weighted_policy_loss.detach(),
                        weighted_value_loss.detach(),
                        entropy_loss.detach(),
                        loss.detach(),
                        policy.current_behavior_approx_kl.detach(),
                        policy.max_abs_log_ratio.detach(),
                    )
                )
            )
            if proximal_logprob is not None and proximal_distributions is not None:
                behavior_proximal_approx_kl_total += float(
                    (old_logprob_batch - proximal_logprob).mean().item()
                )
                with torch.no_grad():
                    proximal_current_kl_total += float(
                        _policy_kl(
                            proximal_distributions,
                            distributions,
                            source_ids,
                            behavior_source_logprob_batch,
                        )
                        .mean()
                        .item()
                    )
                importance_weight = policy.proximal_behavior_ratio
                proximal_behavior_ratio_sum += float(importance_weight.sum().item())
                proximal_behavior_ratio_square_sum += float(importance_weight.square().sum().item())
                proximal_behavior_ratio_min = min(
                    proximal_behavior_ratio_min, float(importance_weight.min().item())
                )
                proximal_behavior_ratio_max = max(
                    proximal_behavior_ratio_max, float(importance_weight.max().item())
                )
                proximal_behavior_ratio_count += importance_weight.numel()
            count += 1
        if trust_region_stopped:
            break
    if metric_batches:
        stacked_metrics = torch.stack(metric_batches)
        summed_metrics = stacked_metrics[:, :9].sum(dim=0)
        maximum_log_ratio = stacked_metrics[:, 9].max().reshape(1)
        metric_values = torch.cat((summed_metrics, maximum_log_ratio)).cpu().tolist()
        for key, value in zip(
            (
                "policy_loss",
                "value_loss",
                "entropy",
                "clip_frac",
                "weighted_policy_loss",
                "weighted_value_loss",
                "entropy_loss",
                "total_loss",
            ),
            metric_values[:8],
            strict=True,
        ):
            totals[key] = value
        current_behavior_approx_kl_total += metric_values[8]
        current_behavior_approx_kl_count += len(metric_batches)
        max_abs_log_ratio = max(max_abs_log_ratio, metric_values[9])
    result = (
        {key: value / max(count, 1) for key, value in totals.items()}
        | {
            "grad_norm": grad_norm,
            "forward_seconds": forward_seconds,
            "model_forward_seconds": model_forward_seconds,
            "loss_seconds": loss_seconds,
            "minibatch_prepare_seconds": minibatch_prepare_seconds,
            "backward_seconds": backward_seconds,
            "grad_prepare_seconds": grad_prepare_seconds,
            "optimizer_step_seconds": optimizer_step_seconds,
            "parameter_sync_seconds": parameter_sync_seconds,
            "proximal_forward_seconds": proximal_forward_seconds,
            "update_total_seconds": time.perf_counter() - update_started,
            "current_behavior_approx_kl": current_behavior_approx_kl_total
            / max(current_behavior_approx_kl_count, 1),
            "max_abs_log_ratio": max_abs_log_ratio,
            "trust_region_stop_count": float(trust_region_stop_count),
            "logits_max_abs": logits_max_abs,
            "value_max_abs": value_max_abs,
            "minibatch_count": float(count),
            "training_epochs": float(args.epochs),
        }
        | optimizer_metrics(optimizer)
    )
    if proximal_ewma is not None:
        ratio_count = max(proximal_behavior_ratio_count, 1)
        ratio_mean = proximal_behavior_ratio_sum / ratio_count
        ratio_variance = max(
            proximal_behavior_ratio_square_sum / ratio_count - ratio_mean * ratio_mean,
            0.0,
        )
        result |= {
            "behavior_proximal_approx_kl": behavior_proximal_approx_kl_total / max(count, 1),
            "proximal_current_kl": proximal_current_kl_total / max(count, 1),
            "proximal_behavior_ratio_mean": ratio_mean,
            "proximal_behavior_ratio_std": math.sqrt(ratio_variance),
            "proximal_behavior_ratio_min": proximal_behavior_ratio_min,
            "proximal_behavior_ratio_max": proximal_behavior_ratio_max,
            "proximal_behavior_ratio_ess_fraction": proximal_behavior_ratio_sum**2
            / max(
                ratio_count * proximal_behavior_ratio_square_sum,
                torch.finfo(torch.float64).tiny,
            ),
            "current_proximal_parameter_rms": proximal_ewma.parameter_rms(
                master_weights.parameters
                if master_weights is not None
                else [parameter for parameter in raw_model.parameters() if parameter.requires_grad]
            ),
            "proximal_ewma_effective_com": proximal_ewma.effective_center_of_mass,
        }
    return result


def _prepare_training_run(
    args: argparse.Namespace,
    saved_config: dict[str, Any],
    checkpoint: LoadedTrainingCheckpoint | None,
) -> Path:
    run_dir = prepare_run_dir(artifact_dir=args.artifact_dir, resume_dir=None)
    if checkpoint is not None:
        source_dir = args.resume_dir.resolve()
        overrides = {
            key: {"before": checkpoint.config.get(key, DEFAULT_CONFIG.get(key)), "after": value}
            for key, value in saved_config.items()
            if value != checkpoint.config.get(key, DEFAULT_CONFIG.get(key))
        }
        lineage = {
            "source_run_dir": str(source_dir),
            "source_checkpoint": str(source_dir / "checkpoint_latest.pt"),
            "global_step": checkpoint.progress.global_step,
            "update": checkpoint.progress.update,
            "overrides": overrides,
        }
        (run_dir / "resume.json").write_text(json.dumps(lineage, indent=2, sort_keys=True) + "\n")
    return run_dir


def initialize_parameters(
    args: argparse.Namespace,
    model: PPOModel,
    master: FP32MasterWeights,
    optimizer: OptimizerLike,
    device: torch.device,
) -> None:
    """Initialize a fresh critic before loading a BC actor; never reset PPO state."""
    if args.resume_dir is not None:
        return
    supervised = False
    if args.init_checkpoint is not None:
        payload = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        supervised = (
            isinstance(payload, dict) and payload.get("format") in SUPERVISED_CHECKPOINT_FORMATS
        )
    if args.critic_warmup_updates and not supervised:
        raise ValueError("critic warmup requires a supervised policy checkpoint")
    if (
        isinstance(optimizer, HybridModularOptimizer)
        and args.modula_initialize
        and (args.init_checkpoint is None or supervised)
    ):
        optimizer.initialize_modular_parameters()
        master.copy_master_to_model()
    if args.init_checkpoint is None:
        return
    if supervised:
        load_policy_checkpoint(
            args.init_checkpoint,
            model=model,
            device=device,
            model_channels=args.model_channels,
            model_blocks=args.model_blocks,
            model_architecture=args.model_architecture,
            model_attention_blocks=args.model_attention_blocks,
            model_attention_heads=args.model_attention_heads,
            model_history_length=args.model_history_length,
        )
    else:
        load_initial_model(
            args.init_checkpoint,
            model=model,
            device=device,
            new_parameter_prefixes=("policy.history_attention.",)
            if args.model_history_length
            else (),
        )
    if supervised:
        # Retain the critic's initialized FP32 weights rather than round-tripping
        # them through the BF16 model while synchronizing the loaded actor.
        with torch.no_grad():
            for (name, target), source in zip(
                master.named_parameters(), master.model_parameters, strict=True
            ):
                if name.startswith("policy."):
                    target.copy_(source.float())
    else:
        master.copy_model_to_master()


def restored_warmup_updates(args: argparse.Namespace, checkpoint: LoadedTrainingCheckpoint) -> int:
    completed = checkpoint.extras.get("critic_warmup_completed_updates", 0)
    if (
        type(completed) is not int
        or not 0 <= completed <= args.critic_warmup_updates
        or (
            args.critic_warmup_updates
            and "critic_warmup_completed_updates" not in checkpoint.extras
        )
    ):
        raise ValueError("checkpoint critic warmup progress is missing or invalid")
    return completed


def main() -> None:
    process_started = time.perf_counter()
    args = parse_args()
    saved_config = config_for_save(vars(args), runtime_keys=RUNTIME_KEYS)
    seed_cursor = TrainingSeedCursor(args.seed_start, args.seed_stride)
    torch.manual_seed(args.seed_start)
    np.random.seed(args.seed_start % (1 << 32))
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    raw_model = create_model(args, device)
    print(f"model parameters: {sum(p.numel() for p in raw_model.parameters()):,}")
    if args.optimizer == "modula":
        print(f"modula input sensitivity: {validate_modula_graph(raw_model.modula_graph()):g}")
    master_weights = FP32MasterWeights(raw_model)
    target_norm_overrides = (
        raw_model.modula_graph_without_history().allocate()
        if args.modula_history_separate_allocation
        else None
    )
    optimizer = build_optimizer(
        model=raw_model,
        master_weights=master_weights,
        config=vars(args),
        target_norm_overrides=target_norm_overrides,
    )
    initialize_parameters(args, raw_model, master_weights, optimizer, device)
    proximal_ewma = (
        ProximalPolicyEWMA(raw_model, master_weights.parameters, args.proximal_ewma_com)
        if args.proximal_ewma
        else None
    )
    scaler = RunningRewardScaler() if args.reward_scale else None
    global_step = update = 0
    warmup_completed = 0
    checkpoint = None
    if args.resume_dir is not None:
        checkpoint = load_latest_training_checkpoint(
            args.resume_dir,
            model=raw_model,
            optimizer=optimizer,
            device=device,
        )
        warmup_completed = restored_warmup_updates(args, checkpoint)
        global_step = checkpoint.progress.global_step
        update = checkpoint.progress.update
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
        scaler_state = checkpoint.extras.get("reward_scaler")
        if scaler is not None and scaler_state is not None:
            if not isinstance(scaler_state, dict):
                raise ValueError("checkpoint reward_scaler state must be an object")
            scaler.load_state_dict(scaler_state)
        master_weights.copy_master_to_model()
        if args.total_steps <= global_step:
            raise ValueError(
                f"total_steps ({args.total_steps}) must be greater than resumed "
                f"global_step ({global_step})"
            )
    if (
        isinstance(optimizer, HybridModularOptimizer)
        and device.type == "cuda"
        and warmup_completed >= args.critic_warmup_updates
    ):
        optimizer.enable_cuda_graph()
    args.run_dir = _prepare_training_run(args, saved_config, checkpoint)
    env = RustVecEnv(
        cargo_server_command(RL_TOOLS_MANIFEST),
        args.num_envs,
        config={
            "fixed_n": args.fixed_n,
            "fixed_k": args.fixed_k,
            "fixed_rho": args.fixed_rho,
            "fixed_beta": args.fixed_beta,
            "max_operations": args.max_operations,
        },
        workers=args.env_workers,
        seed_start=seed_cursor.allocate_block(args.num_envs),
        seed_stride=args.seed_stride,
        cwd=ROOT,
    )
    model: nn.Module = cast(
        nn.Module,
        torch.compile(raw_model, mode="reduce-overhead") if args.compile else raw_model,
    )
    inference_model = _PPOInferenceMethods(raw_model, compile_model=args.compile)
    proximal_model: nn.Module | None = None
    if proximal_ewma is not None:
        proximal_model = cast(
            nn.Module,
            torch.compile(proximal_ewma.model, mode="reduce-overhead")
            if args.compile
            else proximal_ewma.model,
        )
    obs = env.obs
    history_state = (
        torch.full((args.num_envs, args.model_history_length), -1, dtype=torch.int32)
        if args.model_history_length
        else None
    )
    rollout_buffer = RolloutBuffer(
        args.rollout_steps,
        args.num_envs,
        {
            **{
                f"obs_{key}": RolloutFieldSpec(
                    tuple(obs[key].shape[1:]),
                    torch.uint8
                    if obs[key].dtype == np.uint8
                    else (MODEL_DTYPE if device.type == "cuda" else torch.float32),
                    torch.device("cpu")
                    if obs[key].dtype == np.uint8
                    else (device if device.type == "cuda" else torch.device("cpu")),
                )
                for key in OBSERVATION_KEYS[:-1]
            },
            "actions": RolloutFieldSpec((), torch.int64, torch.device("cpu")),
            "logprobs": RolloutFieldSpec((), torch.float32, torch.device("cpu")),
            "source_logprobs": RolloutFieldSpec((), torch.float32, torch.device("cpu")),
            "rewards": RolloutFieldSpec((), torch.float32, torch.device("cpu")),
            "dones": RolloutFieldSpec((), torch.float32, torch.device("cpu")),
            "scores": RolloutFieldSpec((), torch.int64, torch.device("cpu")),
            "masks": RolloutFieldSpec(
                (COMPACT_ACTION_MASK_SIZE,), torch.uint8, torch.device("cpu")
            ),
            **(
                {
                    "history": RolloutFieldSpec(
                        (args.model_history_length,), torch.int32, torch.device("cpu")
                    )
                }
                if history_state is not None
                else {}
            ),
        },
    )
    if args.init_checkpoint is not None:
        # Both branches use the same sampling stream after different model initializations.
        torch.manual_seed(args.seed_start)
    initial_global_step = global_step
    started = time.time()
    timing_totals = {
        "forward_seconds": 0.0,
        "rollout_observation_seconds": 0.0,
        "rollout_store_seconds": 0.0,
        "rollout_gae_seconds": 0.0,
        "rollout_total_seconds": 0.0,
        "critic_forward_seconds": 0.0,
        "critic_next_forward_seconds": 0.0,
        "critic_batch_forward_seconds": 0.0,
        "backward_seconds": 0.0,
        "model_forward_seconds": 0.0,
        "loss_seconds": 0.0,
        "minibatch_prepare_seconds": 0.0,
        "grad_prepare_seconds": 0.0,
        "optimizer_step_seconds": 0.0,
        "parameter_sync_seconds": 0.0,
        "update_total_seconds": 0.0,
        "proximal_forward_seconds": 0.0,
        "env_step_seconds": 0.0,
        "iteration_wall_seconds": 0.0,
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
        while global_step < args.total_steps:
            warming_up = warmup_completed < args.critic_warmup_updates
            iteration_started = time.perf_counter()
            rollout, obs, rollout_timing = collect_rollout(
                inference_model,
                env,
                obs,
                args,
                device,
                scaler,
                seed_cursor=seed_cursor,
                rollout_buffer=rollout_buffer,
                history_state=history_state,
            )
            stats = update_model(
                model,
                raw_model,
                optimizer,
                rollout,
                args,
                device,
                master_weights,
                None if warming_up else proximal_ewma,
                None if warming_up else proximal_model,
                critic_only=warming_up,
            )
            if warming_up:
                warmup_completed += 1
            warmup_finished = warming_up and warmup_completed == args.critic_warmup_updates
            if (
                warmup_finished
                and isinstance(optimizer, HybridModularOptimizer)
                and device.type == "cuda"
            ):
                optimizer.enable_cuda_graph()
            timing_totals["forward_seconds"] += (
                rollout_timing["forward_seconds"] + stats["forward_seconds"]
            )
            for source_key, total_key in {
                "observation_seconds": "rollout_observation_seconds",
                "rollout_store_seconds": "rollout_store_seconds",
                "gae_seconds": "rollout_gae_seconds",
                "rollout_total_seconds": "rollout_total_seconds",
                "critic_forward_seconds": "critic_forward_seconds",
                "critic_next_forward_seconds": "critic_next_forward_seconds",
                "critic_batch_forward_seconds": "critic_batch_forward_seconds",
                "env_step_seconds": "env_step_seconds",
            }.items():
                timing_totals[total_key] += rollout_timing[source_key]
            for key in (
                "backward_seconds",
                "model_forward_seconds",
                "loss_seconds",
                "minibatch_prepare_seconds",
                "grad_prepare_seconds",
                "optimizer_step_seconds",
                "parameter_sync_seconds",
                "update_total_seconds",
                "proximal_forward_seconds",
            ):
                timing_totals[key] += stats[key]
            global_step += args.num_envs * args.rollout_steps
            update += 1
            steps_wall_seconds = time.perf_counter() - process_started
            checkpoint = None
            evaluation_metrics: dict[str, float | int] = {}
            if (
                update % args.checkpoint_interval_updates == 0
                or global_step >= args.total_steps
                or warmup_finished
            ):
                checkpoint = save_training_checkpoint(
                    args.run_dir,
                    model=raw_model,
                    optimizer=optimizer,
                    config=saved_config,
                    progress=TrainingProgress(global_step=global_step, update=update),
                    extras={
                        "critic_warmup_completed_updates": warmup_completed,
                        "seed_cursor": seed_cursor.state_dict(),
                        "reward_scaler": None if scaler is None else scaler.state_dict(),
                        "master_weights": master_weights.state_dict(),
                        "proximal_policy_ewma": (
                            None if proximal_ewma is None else proximal_ewma.state_dict()
                        ),
                    },
                )
                if args.eval_enabled:
                    evaluation_metrics, evaluation = evaluate_policy(inference_model, args, device)
                    append_evaluation_record(
                        args.run_dir,
                        global_step=global_step,
                        update=update,
                        checkpoint_path=checkpoint,
                        evaluation_config={
                            key: getattr(args, key) for key in sorted(EVALUATION_CONFIG_KEYS)
                        },
                        result=evaluation,
                    )
            iteration_wall_seconds = time.perf_counter() - iteration_started
            timing_totals["iteration_wall_seconds"] += iteration_wall_seconds
            elapsed = max(time.time() - started, 1e-6)
            metrics = build_standard_ppo_metrics(
                update=update,
                global_step=global_step,
                elapsed=elapsed,
                rollout=rollout,
                update_stats=stats,
            )
            metrics |= {f"timing/{key}_total": value for key, value in timing_totals.items()}
            metrics["timing/steps_wall_seconds"] = steps_wall_seconds
            metrics["timing/process_wall_seconds"] = time.perf_counter() - process_started
            metrics["timing/process_fps"] = (global_step - initial_global_step) / metrics[
                "timing/process_wall_seconds"
            ]
            metrics["timing/iteration_wall_seconds"] = iteration_wall_seconds
            metrics["timing/iteration_fps"] = (
                args.num_envs * args.rollout_steps / max(iteration_wall_seconds, 1e-6)
            )
            metrics |= {f"timing/rollout/{key}": value for key, value in rollout_timing.items()}
            metrics |= {
                f"timing/update/{key}": stats[key]
                for key in (
                    "forward_seconds",
                    "model_forward_seconds",
                    "loss_seconds",
                    "minibatch_prepare_seconds",
                    "backward_seconds",
                    "grad_prepare_seconds",
                    "optimizer_step_seconds",
                    "parameter_sync_seconds",
                    "proximal_forward_seconds",
                    "update_total_seconds",
                )
            }
            metrics |= {
                "train/current_behavior_approx_kl": stats["current_behavior_approx_kl"],
                "train/ppo_epochs": stats["training_epochs"],
                "train/minibatch_count": stats["minibatch_count"],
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
            metrics |= evaluation_metrics
            metrics["train/critic_warmup_active"] = int(warming_up)
            metrics["train/critic_warmup_completed_updates"] = warmup_completed
            metrics["train/next_seed_start"] = seed_cursor.next_seed_start
            with (args.run_dir / "metrics.jsonl").open("a") as metrics_file:
                metrics_file.write(json.dumps(metrics) + "\n")
            if checkpoint is not None:
                update_run_state(
                    args.run_dir,
                    global_step=global_step,
                    update=update,
                    wandb_run_id=None if wandb_run is None else wandb_run.id,
                )
            timing_suffix = ""
            if args.timing_log_interval and update % args.timing_log_interval == 0:
                timing_suffix = (
                    " timing="
                    f"rollout:{rollout_timing['rollout_total_seconds']:.3f}s"
                    f"(obs {rollout_timing['observation_seconds']:.3f}"
                    f"/actor {rollout_timing['forward_seconds']:.3f}"
                    f"/critic {rollout_timing['critic_forward_seconds']:.3f}"
                    f"/env {rollout_timing['env_step_seconds']:.3f}"
                    f"/gae {rollout_timing['gae_seconds']:.3f})"
                    f" update:{stats['update_total_seconds']:.3f}s"
                    f"(fwd {stats['model_forward_seconds']:.3f}"
                    f"/bwd {stats['backward_seconds']:.3f}"
                    f"/grad {stats['grad_prepare_seconds']:.3f}"
                    f"/opt {stats['optimizer_step_seconds']:.3f}"
                    f"/proj {stats.get('timing/optimizer_project_seconds', 0.0):.3f}"
                    f"/prox {stats['proximal_forward_seconds']:.3f}"
                    f"/sync {stats['parameter_sync_seconds']:.3f})"
                    f" mb={int(stats['minibatch_count'])}"
                    f" trust_stop={int(stats['trust_region_stop_count'])}"
                )
            print(
                f"phase={'critic_warmup' if warming_up else 'ppo'} "
                f"update={update} step={global_step} fps={metrics['summary/fps']:.1f} "
                f"iter_fps={metrics['timing/iteration_fps']:.1f} "
                f"wall={steps_wall_seconds:.1f}s mb={int(stats['minibatch_count'])} "
                f"mean_reward={metrics['train/mean_reward']:.5f} "
                f"explained_variance={metrics['train/explained_variance']:.5f} "
                f"epochs={int(stats['training_epochs'])} "
                f"policy_loss={stats['policy_loss']:.5f} value_loss={stats['value_loss']:.5f} "
                f"entropy={stats['entropy']:.5f} "
                f"critic_forward_total={timing_totals['critic_forward_seconds']:.3f} "
                f"{timing_suffix} "
                f"checkpoint={checkpoint}",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log(metrics, step=global_step)
    finally:
        env.close()
        finish_wandb(wandb_run)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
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
            if key in OPTIONAL_INTEGER_CONFIG_KEYS:
                parser.add_argument(option, dest=key, type=int, default=argparse.SUPPRESS)
            elif key in OPTIONAL_FLOAT_CONFIG_KEYS:
                parser.add_argument(option, dest=key, type=float, default=argparse.SUPPRESS)
            else:
                parser.add_argument(option, dest=key, default=argparse.SUPPRESS)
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
        allowed_resume_override_keys=RESUME_ALLOWED_OVERRIDE_KEYS,
        path_keys=("artifact_dir",),
    )
    config["resume_dir"] = resume_dir
    config["init_checkpoint"] = init_checkpoint
    if type(config["critic_warmup_updates"]) is not int or config["critic_warmup_updates"] < 0:
        raise ValueError("critic_warmup_updates must be a nonnegative integer")
    if config["critic_warmup_updates"] and init_checkpoint is None and resume_dir is None:
        raise ValueError("critic warmup requires a BC init checkpoint or a resumed warmup run")
    if not isinstance(config["env_workers"], int) or config["env_workers"] < 0:
        raise ValueError("env_workers must be a non-negative integer")
    if config["model_architecture"] not in {
        CNN_ARCHITECTURE,
        TOWER_ATTENTION_ARCHITECTURE,
        GRID_TOWER_ATTENTION_ARCHITECTURE,
        SUFFIX_DOT_ARCHITECTURE,
        SUFFIX_DOT_FUSION_ARCHITECTURE,
    }:
        raise ValueError("unsupported AHC072 model architecture")
    if config["model_context"] not in {"none", "attention"}:
        raise ValueError("unsupported encoder context")
    if config["model_context"] == "attention" and config["model_architecture"] != CNN_ARCHITECTURE:
        raise ValueError("cell attention context requires CNN architecture")
    if config["model_history_length"] < 0 or (
        config["model_history_length"]
        and config["model_architecture"]
        not in {
            GRID_TOWER_ATTENTION_ARCHITECTURE,
            SUFFIX_DOT_ARCHITECTURE,
            SUFFIX_DOT_FUSION_ARCHITECTURE,
        }
    ):
        raise ValueError("model_history_length requires grid tower attention architecture")
    if config["modula_history_separate_allocation"] and (
        config["optimizer"] != "modula" or not config["model_history_length"]
    ):
        raise ValueError("separate history allocation requires Modula and action history")
    for key in (
        "model_channels",
        "model_blocks",
        "model_attention_blocks",
        "model_attention_heads",
    ):
        if config[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if (
        config["model_architecture"]
        in {
            TOWER_ATTENTION_ARCHITECTURE,
            GRID_TOWER_ATTENTION_ARCHITECTURE,
            SUFFIX_DOT_ARCHITECTURE,
            SUFFIX_DOT_FUSION_ARCHITECTURE,
        }
        or config["model_context"] == "attention"
    ):
        if config["model_channels"] % config["model_attention_heads"]:
            raise ValueError("attention heads must divide channels")
        if config["compile"] and config["model_architecture"] == TOWER_ATTENTION_ARCHITECTURE:
            raise ValueError("tower attention requires compile=false for variable-length tokens")
    if config["checkpoint_interval_updates"] <= 0:
        raise ValueError("checkpoint_interval_updates must be positive")
    if config["timing_log_interval"] < 0:
        raise ValueError("timing_log_interval must be non-negative")
    if not math.isfinite(config["proximal_ewma_com"]) or config["proximal_ewma_com"] <= 0.0:
        raise ValueError("proximal_ewma_com must be finite and positive")
    if not math.isfinite(config["gamma"]) or not 0 < config["gamma"] <= 1:
        raise ValueError("gamma must be finite and in (0, 1]")
    if config["eval_temperature"] < 0.0:
        raise ValueError("eval_temperature must be non-negative")
    if config["eval_seed_num"] <= 0:
        raise ValueError("eval_seed_num must be positive")
    if config["eval_seed_stride"] <= 0:
        raise ValueError("eval_seed_stride must be positive")
    if not 1 <= config["max_operations"] <= 100_000:
        raise ValueError("max_operations must be in 1..=100000")
    if not 1 <= config["eval_max_operations"] <= 100_000:
        raise ValueError("eval_max_operations must be in 1..=100000")
    uint64_max = np.iinfo(np.uint64).max
    if not 0 <= config["eval_seed_start"] <= uint64_max:
        raise ValueError("eval_seed_start must fit in uint64")
    if (
        config["eval_seed_start"] + (config["eval_seed_num"] - 1) * config["eval_seed_stride"]
        > uint64_max
    ):
        raise ValueError("evaluation seed range must fit in uint64")
    return argparse.Namespace(**config)


if __name__ == "__main__":
    main()
