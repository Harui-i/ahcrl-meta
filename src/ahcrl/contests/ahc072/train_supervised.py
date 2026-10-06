"""AHC072 Rust teacher trajectories for supervised policy training."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ahcrl.nn.modula import ModularReadoutLinear
from ahcrl.training import (
    FP32MasterWeights,
    HybridModularOptimizer,
    OptimizerLike,
    WandbConfig,
    build_optimizer,
    config_for_save,
    finish_wandb,
    init_wandb,
    optimizer_metrics,
    prepare_run_dir,
    resolve_config,
    write_config,
)

from .encoder import ACTIONS_PER_SOURCE, MAX_BOARD_SIZE, MAX_COLORS, MAX_STACK_HEIGHT
from .model import (
    CANDIDATE_ARCHITECTURES,
    CNN_ARCHITECTURE,
    GRID_TOWER_ATTENTION_ARCHITECTURE,
    SUFFIX_BFS_ARCHITECTURE,
    SUFFIX_DOT_ARCHITECTURE,
    SUFFIX_DOT_FUSION_ARCHITECTURE,
    SUFFIX_GOAL_ARCHITECTURE,
    TOWER_ATTENTION_ARCHITECTURE,
    PPOModel,
)
from .supervised_split import prepare_split
from .teacher_data import MAGIC as MAGIC
from .teacher_data import TeacherDataset as TeacherDataset
from .teacher_data import _split_episodes as _split_episodes

ROOT = Path(__file__).resolve().parents[4]
BOARD_AREA = MAX_BOARD_SIZE * MAX_BOARD_SIZE
TASK_CLASSES = {"terrain": 14, "height": 9, "top": 12, "bottom": 12, "color_count": 9}
CLASSIFICATION_TASKS = tuple(TASK_CLASSES)
IGNORE = -100
DEFAULT_CONFIG: dict[str, Any] = {
    "dataset": ROOT / "contests/ahc-072/artifacts/teacher/teacher_data.bin",
    "artifact_dir": ROOT / "contests/ahc-072/artifacts/supervised",
    "epochs": 20,
    "initial_step": 0,
    "max_steps": 0,
    "batch_size": 64,
    "gradient_accumulation_steps": 1,
    "precision": "fp32",
    "log_interval_steps": 100,
    "validation_interval_steps": 1000,
    "validation_fraction": 0.1,
    "eval_enabled": True,
    "eval_seed_start": 0,
    "eval_seed_num": 100,
    "eval_seed_stride": 1,
    "eval_temperature": 0.0,
    "eval_fixed_n": None,
    "eval_fixed_k": None,
    "eval_fixed_rho": None,
    "eval_fixed_beta": None,
    "eval_max_operations": 1024,
    "eval_num_envs": 64,
    "eval_env_workers": 0,
    "seed": 0,
    "split_seed": 0,
    "data_seed": 0,
    "split_manifest": None,
    "exclude_eval_seeds": True,
    "device": "auto",
    "num_workers": 0,
    "optimizer": "modula",
    "lr": 0.0017234895,
    "weight_decay": 0.0,
    "modula_momentum": 0.95,
    "modula_nesterov": False,
    "modula_diagnostics_interval": 10,
    "modula_initialize": True,
    "modula_project": False,
    "max_grad_norm": 0.5,
    "auxiliary_tasks": list(CLASSIFICATION_TASKS),
    "auxiliary_loss_weight": 1.0,
    "model_channels": 64,
    "model_blocks": 2,
    "model_architecture": CNN_ARCHITECTURE,
    "model_attention_blocks": 2,
    "model_attention_heads": 4,
    "model_history_length": 0,
    "wandb_enabled": False,
    "wandb_project": "ahcrl-meta-ahc072",
    "wandb_entity": None,
    "wandb_name": None,
    "wandb_mode": "online",
    "wandb_tags": ["ahc072", "supervised", "imitation"],
}
RUNTIME_KEYS = {"run_dir", "init_checkpoint"}
WANDB_KEYS = {
    "wandb_enabled",
    "wandb_project",
    "wandb_entity",
    "wandb_name",
    "wandb_mode",
    "wandb_tags",
}


def _action_layout() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    source, retained, landing, path = [], [], [], []
    deltas = ((-1, 0), (1, 0), (0, -1), (0, 1))
    for cell in range(BOARD_AREA):
        row, col = divmod(cell, MAX_BOARD_SIZE)
        for keep in range(MAX_STACK_HEIGHT):
            for dr, dc in deltas:
                for length in range(1, keep + 2):
                    cells = [
                        (row + dr * distance) * MAX_BOARD_SIZE + col + dc * distance
                        if 0 <= row + dr * distance < MAX_BOARD_SIZE
                        and 0 <= col + dc * distance < MAX_BOARD_SIZE
                        else -1
                        for distance in range(1, length + 1)
                    ]
                    source.append(cell)
                    retained.append(keep)
                    landing.append(cells[-1])
                    path.append(cells + [-2] * (MAX_STACK_HEIGHT - length))
    return tuple(
        torch.tensor(values, dtype=torch.long) for values in (source, retained, landing, path)
    )  # type: ignore[return-value]


ACTION_SOURCE, ACTION_RETAINED, ACTION_LANDING, ACTION_PATH = _action_layout()


def _action_mask(floor: torch.Tensor, stacks: torch.Tensor) -> torch.Tensor:
    batch = floor.shape[0]
    device = floor.device
    floor_flat = floor.reshape(batch, BOARD_AREA).bool()
    heights = stacks.reshape(batch, MAX_STACK_HEIGHT, BOARD_AREA).ne(0).sum(dim=1)
    source = ACTION_SOURCE.to(device)
    retained = ACTION_RETAINED.to(device)
    landing = ACTION_LANDING.to(device)
    path = ACTION_PATH.to(device)
    source_height = heights[:, source]
    mask = retained.unsqueeze(0) < source_height
    mask &= (
        heights[:, landing.clamp_min(0)] + source_height - retained.unsqueeze(0) <= MAX_STACK_HEIGHT
    )
    mask &= landing.ge(0).unsqueeze(0)
    for distance in range(MAX_STACK_HEIGHT):
        crossed = path[:, distance]
        mask &= crossed.eq(-2) | (crossed.ge(0) & floor_flat[:, crossed.clamp_min(0)])
    return mask


class PolicyNetwork(nn.Module):
    def __init__(
        self,
        channels: int,
        blocks: int,
        *,
        architecture: str = CNN_ARCHITECTURE,
        attention_blocks: int = 2,
        attention_heads: int = 4,
        history_length: int = 0,
        auxiliary_tasks: tuple[str, ...] = CLASSIFICATION_TASKS,
    ) -> None:
        super().__init__()
        self.policy = PPOModel(
            architecture=architecture,
            channels=channels,
            spatial_blocks=blocks,
            attention_blocks=attention_blocks,
            attention_heads=attention_heads,
            history_length=history_length,
        ).policy
        self.architecture = architecture
        self.history_length = history_length
        self.model_channels = channels
        self.model_blocks = blocks
        self.model_attention_blocks = attention_blocks
        self.model_attention_heads = attention_heads
        self.auxiliary_tasks = auxiliary_tasks
        self.policy.auxiliary_heads = nn.ModuleDict(
            {
                task: ModularReadoutLinear(
                    channels, TASK_CLASSES[task] * (MAX_COLORS if task == "color_count" else 1)
                )
                for task in auxiliary_tasks
            }
        )

    def forward(self, floor, nests, stacks, mask, sources, history=None):
        if history is None or history.shape[1] == 0:
            logits, features = self.policy.forward_with_features(
                floor, nests, stacks, mask, sources
            )
        else:
            logits, features = cast(Any, self.policy).forward_with_features(
                floor, nests, stacks, mask, sources, history
            )
        cells = features.flatten(2).transpose(1, 2)
        outputs = {task: self.policy.auxiliary_heads[task](cells) for task in self.auxiliary_tasks}
        if "color_count" in outputs:
            outputs["color_count"] = outputs["color_count"].reshape(
                *cells.shape[:2], MAX_COLORS, TASK_CLASSES["color_count"]
            )
        return logits, outputs


class PolicyDataset(Dataset[tuple[torch.Tensor, ...]]):
    """Add episode dimensions needed to mask padded cells and absent colors."""

    def __init__(self, data: TeacherDataset, history_length: int = 0) -> None:
        self.data = data
        self.history_length = history_length

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        episode, _ = self.data.locate(index)
        n, k = self.data.dimensions[episode]
        return (
            *self.data[index],
            torch.tensor(n),
            torch.tensor(k),
            self.data.action_history(index, self.history_length),
        )


def _build_auxiliary_targets(batch) -> dict[str, torch.Tensor]:
    floor, nests, stacks, _actions, n, k = batch[:6]
    floor, nests, stacks = floor.long(), nests.long(), stacks.long()
    coords = torch.arange(MAX_BOARD_SIZE, device=floor.device)
    inside = (coords[None, :, None] < n[:, None, None]) & (coords[None, None, :] < n[:, None, None])
    valid_floor = inside & floor.bool()
    heights = stacks.ne(0).sum(dim=1)
    occupied = valid_floor & heights.gt(0)
    terrain = torch.where(floor.bool(), torch.where(nests.gt(0), nests + 1, 1), 0)
    top = stacks.gather(1, (heights - 1).clamp_min(0)[:, None]).squeeze(1) - 1
    colors = torch.arange(1, MAX_COLORS + 1, device=floor.device)
    counts = stacks[..., None].eq(colors).sum(dim=1)
    count_mask = valid_floor[..., None] & (colors[None, None, None, :] <= k[:, None, None, None])
    return {
        "terrain": terrain.masked_fill(~inside, IGNORE).flatten(1),
        "height": heights.masked_fill(~valid_floor, IGNORE).flatten(1),
        "top": top.masked_fill(~occupied, IGNORE).flatten(1),
        "bottom": (stacks[:, 0] - 1).masked_fill(~occupied, IGNORE).flatten(1),
        "color_count": counts.masked_fill(~count_mask, IGNORE).flatten(1, 2),
    }


def _auxiliary_task_losses(outputs, targets, normalizers=None) -> dict[str, torch.Tensor]:
    losses = {}
    for task, logits in outputs.items():
        labels = targets[task]
        loss = nn.functional.cross_entropy(
            logits.float().reshape(-1, TASK_CLASSES[task]),
            labels.reshape(-1),
            ignore_index=IGNORE,
            reduction="none",
        ).reshape_as(labels)
        valid = labels.ne(IGNORE)
        denominator = valid.sum() if normalizers is None else normalizers[task]
        if int(denominator) > 0:
            losses[task] = loss.sum() / denominator
    return losses


def _loss_and_accuracy(
    model: PolicyNetwork,
    batch,
    device: torch.device,
    auxiliary_loss_weight: float = 1.0,
    normalization: tuple[int, dict[str, int]] | None = None,
):
    floor, nests, stacks, actions, n, k = (value.to(device) for value in batch[:6])
    history = batch[6].to(device) if len(batch) > 6 and batch[6].shape[1] else None
    mask = _action_mask(floor, stacks)
    if not bool(mask.gather(1, actions[:, None]).all().item()):
        raise ValueError("teacher dataset contains an illegal action")
    sources = actions // ACTIONS_PER_SOURCE
    local_actions = actions % ACTIONS_PER_SOURCE
    source_mask = mask.reshape(-1, BOARD_AREA, ACTIONS_PER_SOURCE).any(dim=-1)
    selected_mask = mask.reshape(-1, BOARD_AREA, ACTIONS_PER_SOURCE)[
        torch.arange(actions.shape[0], device=device), sources
    ]
    (source_logits, local_logits), auxiliary_outputs = model(
        floor, nests, stacks, mask, sources, history
    )
    source_logits = source_logits.float().masked_fill(~source_mask, -1e9)
    local_logits = local_logits.float().masked_fill(~selected_mask, -1e9)
    source_loss = nn.functional.cross_entropy(source_logits, sources)
    local_loss = nn.functional.cross_entropy(local_logits, local_actions)
    source_correct = (source_logits.argmax(dim=-1) == sources).float().mean()
    local_correct = (local_logits.argmax(dim=-1) == local_actions).float().mean()
    joint_correct = (
        ((source_logits.argmax(dim=-1) == sources) & (local_logits.argmax(dim=-1) == local_actions))
        .float()
        .mean()
    )
    imitation_loss = source_loss + local_loss
    if normalization is not None:
        imitation_loss = imitation_loss * (actions.numel() / normalization[0])
    task_losses = _auxiliary_task_losses(
        auxiliary_outputs,
        _build_auxiliary_targets((floor, nests, stacks, actions, n, k)),
        None if normalization is None else normalization[1],
    )
    auxiliary_loss = (
        torch.stack(tuple(task_losses.values())).mean()
        if task_losses
        else imitation_loss.new_zeros(())
    )
    metrics = {"imitation_loss": imitation_loss, "auxiliary_loss": auxiliary_loss, **task_losses}
    return (
        imitation_loss + auxiliary_loss_weight * auxiliary_loss,
        source_correct,
        local_correct,
        joint_correct,
        metrics,
    )


def _batch_normalization(batch) -> tuple[int, dict[str, int]]:
    """Count full-batch auxiliary labels without allocating color-count targets."""
    floor, _nests, stacks, actions, n, k = batch[:6]
    coords = torch.arange(MAX_BOARD_SIZE, device=floor.device)
    inside = (coords[None, :, None] < n[:, None, None]) & (coords[None, None, :] < n[:, None, None])
    valid = inside & floor.bool()
    occupied = valid & stacks.ne(0).any(dim=1)
    return actions.numel(), {
        "terrain": int(inside.sum()),
        "height": int(valid.sum()),
        "top": int(occupied.sum()),
        "bottom": int(occupied.sum()),
        "color_count": int((valid.sum(dim=(1, 2)) * k).sum()),
    }


def _run_batch(
    model, batch, device, args, *, backward: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Split one effective batch; accumulate FP32 gradients and detached metrics."""
    size = batch[3].numel()
    chunks = min(args.gradient_accumulation_steps, size)
    normalization = _batch_normalization(batch) if chunks > 1 else None
    parts = [torch.tensor_split(value, chunks) for value in batch]
    totals = [torch.zeros((), device=device) for _ in range(4)]
    metrics: dict[str, torch.Tensor] = {}
    for index in range(chunks):
        microbatch = tuple(part[index] for part in parts)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"):
            kwargs = {} if normalization is None else {"normalization": normalization}
            loss, source, local, joint, losses = _loss_and_accuracy(
                model, microbatch, device, args.auxiliary_loss_weight, **kwargs
            )
        if backward:
            loss.backward()
        weight = microbatch[3].numel() / size
        for position, value in enumerate((loss, source, local, joint)):
            totals[position] += value.detach().float() * (1.0 if position == 0 else weight)
        for key, value in losses.items():
            metrics[key] = metrics.get(key, totals[0].new_zeros(())) + value.detach().float()
    return totals[0], totals[1], totals[2], totals[3], metrics


SUPERVISED_CHECKPOINT_FORMATS = {
    "ahc072_supervised_policy_v1",
    "ahc072_supervised_policy_v2",
    "ahc072_supervised_policy_v3",
}


def save_policy_checkpoint(
    path: Path,
    model: PolicyNetwork,
    args: argparse.Namespace,
    *,
    epoch: int,
    step: int,
    split_id: str,
    selection_metric: str,
    selection_value: float,
    evaluation: dict[str, Any] | None = None,
) -> None:
    if evaluation is None and args.eval_enabled:
        evaluation = {key: value for key, value in vars(args).items() if key.startswith("eval_")}
    payload = {
        "format": "ahc072_supervised_policy_v3",
        **{
            key: getattr(args, key)
            for key in (
                "model_channels",
                "model_blocks",
                "model_architecture",
                "model_attention_blocks",
                "model_attention_heads",
                "model_history_length",
            )
        },
        "policy": {
            key: value
            for key, value in model.policy.state_dict().items()
            if not key.startswith("auxiliary_heads.")
        },
        "auxiliary_heads": model.policy.auxiliary_heads.state_dict(),
        "epoch": epoch,
        "optimizer_step": step,
        "split_id": split_id,
        "selection_metric": selection_metric,
        "selection_value": selection_value,
        "evaluation": evaluation,
    }
    if selection_metric == "validation/loss":
        payload["best_validation_loss"] = selection_value
    torch.save(payload, path)


def load_policy_checkpoint(
    path: Path,
    *,
    model: PPOModel | PolicyNetwork,
    device: torch.device,
    model_channels: int,
    model_blocks: int,
    model_architecture: str = CNN_ARCHITECTURE,
    model_attention_blocks: int = 2,
    model_attention_heads: int = 4,
    model_history_length: int = 0,
) -> None:
    payload = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") not in SUPERVISED_CHECKPOINT_FORMATS:
        raise ValueError(f"unsupported supervised policy checkpoint: {path}")
    if (
        payload.get("model_channels") != model_channels
        or payload.get("model_blocks") != model_blocks
    ):
        raise ValueError("supervised checkpoint model shape does not match PPO configuration")
    saved_architecture = payload.get("model_architecture", CNN_ARCHITECTURE)
    if saved_architecture != model_architecture or model.architecture != model_architecture:
        raise ValueError(
            "supervised checkpoint model architecture does not match PPO configuration"
        )
    if payload["format"] in {"ahc072_supervised_policy_v2", "ahc072_supervised_policy_v3"} and (
        payload.get("model_attention_blocks") != model_attention_blocks
        or payload.get("model_attention_heads") != model_attention_heads
    ):
        raise ValueError("supervised checkpoint attention shape does not match PPO configuration")
    if payload.get("model_history_length", 0) != model_history_length:
        raise ValueError("supervised checkpoint history length does not match PPO configuration")
    if not isinstance(payload.get("policy"), dict):
        raise ValueError("supervised checkpoint is missing policy weights")
    if getattr(model, "history_length", 0) != model_history_length:
        raise ValueError("model history length does not match requested checkpoint shape")
    if isinstance(model, PolicyNetwork):
        missing, unexpected = model.policy.load_state_dict(payload["policy"], strict=False)
        expected_missing = {
            key for key in model.policy.state_dict() if key.startswith("auxiliary_heads.")
        }
        if set(missing) != expected_missing or unexpected:
            raise ValueError("supervised checkpoint policy parameters do not match model")
        if isinstance(payload.get("auxiliary_heads"), dict):
            model.policy.auxiliary_heads.load_state_dict(payload["auxiliary_heads"], strict=True)
    else:
        model.policy.load_state_dict(payload["policy"], strict=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AHC072 policy from Rust teacher data")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--init-checkpoint", type=Path)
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
        elif key == "split_manifest":
            parser.add_argument(option, type=Path, default=argparse.SUPPRESS)
        elif key == "optimizer":
            parser.add_argument(option, choices=("modula", "adamw"), default=argparse.SUPPRESS)
        else:
            parser.add_argument(option, type=type(default), default=argparse.SUPPRESS)
    parser.add_argument(
        "--wandb", dest="wandb_enabled", action="store_true", default=argparse.SUPPRESS
    )
    parser.add_argument(
        "--no-wandb", dest="wandb_enabled", action="store_false", default=argparse.SUPPRESS
    )
    for key in ("project", "entity", "name", "mode"):
        parser.add_argument("--wandb-" + key, dest="wandb_" + key, default=argparse.SUPPRESS)
    parser.add_argument(
        "--wandb-tag", dest="wandb_tags", action="append", default=argparse.SUPPRESS
    )
    cli = vars(parser.parse_args(argv))
    init_checkpoint = cli.pop("init_checkpoint", None)
    config = resolve_config(
        DEFAULT_CONFIG,
        cli_values=cli,
        config_path=cli.pop("config", None),
        resume_dir=None,
        allowed_resume_override_keys=(),
        path_keys=("dataset", "artifact_dir", "split_manifest"),
    )
    config["init_checkpoint"] = init_checkpoint
    for key in (
        "epochs",
        "batch_size",
        "gradient_accumulation_steps",
        "log_interval_steps",
        "validation_interval_steps",
        "model_channels",
        "model_blocks",
        "model_attention_blocks",
        "model_attention_heads",
        "eval_seed_num",
        "eval_seed_stride",
        "eval_max_operations",
        "eval_num_envs",
    ):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if config["precision"] not in {"fp32", "bf16"}:
        raise ValueError("precision must be fp32 or bf16")
    if not isinstance(config["initial_step"], int) or config["initial_step"] < 0:
        raise ValueError("initial_step must be a nonnegative integer")
    if not isinstance(config["max_steps"], int) or config["max_steps"] < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    if config["max_steps"] and config["max_steps"] <= config["initial_step"]:
        raise ValueError("max_steps must be greater than initial_step")
    for key in ("seed", "split_seed", "data_seed"):
        if type(config[key]) is not int or not 0 <= config[key] < 2**64:
            raise ValueError(f"{key} must be a uint64 integer")
    if type(config["exclude_eval_seeds"]) is not bool:
        raise ValueError("exclude_eval_seeds must be a boolean")
    if type(config["eval_seed_start"]) is not int or not 0 <= config["eval_seed_start"] < 2**64:
        raise ValueError("eval_seed_start must be a uint64 integer")
    if (
        config["eval_seed_start"] + (config["eval_seed_num"] - 1) * config["eval_seed_stride"]
        >= 2**64
    ):
        raise ValueError("evaluation seed range overflows uint64")
    tasks = config["auxiliary_tasks"]
    if (
        not isinstance(tasks, list)
        or len(set(tasks)) != len(tasks)
        or set(tasks) - TASK_CLASSES.keys()
    ):
        raise ValueError("auxiliary_tasks must contain distinct supported task names")
    if not math.isfinite(config["auxiliary_loss_weight"]) or config["auxiliary_loss_weight"] < 0:
        raise ValueError("auxiliary_loss_weight must be nonnegative and finite")
    if not 0 < config["validation_fraction"] < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if config["num_workers"] < 0:
        raise ValueError("num_workers must be nonnegative")
    if config["eval_env_workers"] < 0:
        raise ValueError("eval_env_workers must be nonnegative")
    if not 1 <= config["eval_max_operations"] <= 100_000:
        raise ValueError("eval_max_operations must be in 1..=100000")
    if config["eval_temperature"] < 0:
        raise ValueError("eval_temperature must be nonnegative")
    if config["optimizer"] not in {"modula", "adamw"}:
        raise ValueError("optimizer must be modula or adamw")
    if config["model_architecture"] not in {
        CNN_ARCHITECTURE,
        TOWER_ATTENTION_ARCHITECTURE,
        GRID_TOWER_ATTENTION_ARCHITECTURE,
        SUFFIX_DOT_ARCHITECTURE,
        SUFFIX_DOT_FUSION_ARCHITECTURE,
        SUFFIX_GOAL_ARCHITECTURE,
        SUFFIX_BFS_ARCHITECTURE,
        *CANDIDATE_ARCHITECTURES,
    }:
        raise ValueError("unsupported AHC072 model architecture")
    if config["model_architecture"] in {
        TOWER_ATTENTION_ARCHITECTURE,
        GRID_TOWER_ATTENTION_ARCHITECTURE,
        SUFFIX_DOT_ARCHITECTURE,
        SUFFIX_DOT_FUSION_ARCHITECTURE,
        SUFFIX_GOAL_ARCHITECTURE,
        SUFFIX_BFS_ARCHITECTURE,
        *CANDIDATE_ARCHITECTURES,
    } and (config["model_channels"] % config["model_attention_heads"]):
        raise ValueError("attention heads must divide channels")
    if (
        not isinstance(config["model_history_length"], int)
        or config["model_history_length"] < 0
        or (
            config["model_history_length"]
            and config["model_architecture"]
            not in {
                GRID_TOWER_ATTENTION_ARCHITECTURE,
                SUFFIX_DOT_ARCHITECTURE,
                SUFFIX_DOT_FUSION_ARCHITECTURE,
                SUFFIX_GOAL_ARCHITECTURE,
                SUFFIX_BFS_ARCHITECTURE,
                *CANDIDATE_ARCHITECTURES,
            }
        )
    ):
        raise ValueError("model history requires grid tower attention architecture")
    if not math.isfinite(config["lr"]) or config["lr"] <= 0:
        raise ValueError("lr must be positive and finite")
    return argparse.Namespace(**config)


def main() -> None:
    args = parse_args()
    if not args.dataset.is_file():
        raise FileNotFoundError(args.dataset)
    dataset = TeacherDataset(args.dataset)
    try:
        excluded_seeds = (
            set(
                range(
                    args.eval_seed_start,
                    args.eval_seed_start + args.eval_seed_num * args.eval_seed_stride,
                    args.eval_seed_stride,
                )
            )
            if args.eval_enabled and args.exclude_eval_seeds
            else set()
        )
        split = prepare_split(
            dataset,
            args.dataset,
            fraction=args.validation_fraction,
            seed=args.split_seed,
            excluded_seeds=excluded_seeds,
            manifest_path=args.split_manifest,
        )
        train_ids, valid_ids = split["train"], split["validation"]
        train_data = TeacherDataset(args.dataset, train_ids)
        valid_data = TeacherDataset(args.dataset, valid_ids)
        try:
            if len(train_data) == 0 or len(valid_data) == 0:
                raise ValueError("both training and validation need teacher actions")
            train_loader = DataLoader(
                PolicyDataset(train_data, args.model_history_length),
                batch_size=args.batch_size,
                shuffle=True,
                generator=torch.Generator().manual_seed(args.data_seed),
                num_workers=args.num_workers,
            )
            valid_loader = DataLoader(
                PolicyDataset(valid_data, args.model_history_length),
                generator=torch.Generator().manual_seed(args.data_seed),
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
            device = torch.device(
                "cuda"
                if args.device == "auto" and torch.cuda.is_available()
                else "cpu"
                if args.device == "auto"
                else args.device
            )
            torch.manual_seed(args.seed)
            model = PolicyNetwork(
                args.model_channels,
                args.model_blocks,
                architecture=args.model_architecture,
                attention_blocks=args.model_attention_blocks,
                attention_heads=args.model_attention_heads,
                history_length=args.model_history_length,
                auxiliary_tasks=tuple(args.auxiliary_tasks),
            ).to(device)
            if args.init_checkpoint is not None:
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
            master = FP32MasterWeights(model)
            optimizer: OptimizerLike = build_optimizer(
                model=model, master_weights=master, config=vars(args)
            )
            if (
                isinstance(optimizer, HybridModularOptimizer)
                and args.modula_initialize
                and args.init_checkpoint is None
            ):
                optimizer.initialize_modular_parameters()
                master.copy_master_to_model()
            run_dir = prepare_run_dir(artifact_dir=args.artifact_dir, resume_dir=None)
            (run_dir / "split.json").write_text(json.dumps(split, indent=2) + "\n")
            print(
                f"split: {split['id']} "
                + str(
                    {
                        key: {field: value for field, value in summary.items() if field != "seeds"}
                        for key, summary in split["summary"].items()
                    }
                )
            )
            args.run_dir = run_dir
            saved_config = config_for_save(vars(args), runtime_keys=RUNTIME_KEYS)
            write_config(run_dir, saved_config)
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
                run_id=None,
                step_metric="optimizer_step",
            )
            best_loss = float("inf")
            best_score = float("inf")
            step = args.initial_step
            stop_training = False
            started = time.time()
            try:
                for epoch in range(1, args.epochs + 1):
                    for batch_index, batch in enumerate(train_loader):
                        model.train()
                        # The optimizer owns separate FP32 master weights.
                        model.zero_grad(set_to_none=True)
                        (
                            loss,
                            source_accuracy,
                            local_accuracy,
                            joint_accuracy,
                            loss_metrics,
                        ) = _run_batch(model, batch, device, args, backward=True)
                        optimizer.zero_grad(set_to_none=True)
                        master.copy_gradients_from_model()
                        if isinstance(optimizer, HybridModularOptimizer):
                            grad_norm = optimizer.validate_gradients()
                        else:
                            grad_norm = float(
                                nn.utils.clip_grad_norm_(
                                    master.parameters, args.max_grad_norm
                                ).item()
                            )
                        optimizer.step()
                        master.copy_master_to_model()
                        step += 1
                        reached_max_steps = bool(args.max_steps and step >= args.max_steps)
                        is_epoch_end = batch_index + 1 == len(train_loader) or reached_max_steps
                        validate = step % args.validation_interval_steps == 0 or is_epoch_end
                        metrics: dict[str, float | int] = {
                            "optimizer_step": step,
                            "epoch": epoch,
                            "train/loss": float(loss.item()),
                            "train/source_accuracy": float(source_accuracy.item()),
                            "train/action_accuracy": float(local_accuracy.item()),
                            "train/joint_accuracy": float(joint_accuracy.item()),
                            "train/grad_norm": grad_norm,
                            "train/effective_batch_size": batch[3].numel(),
                            "timing/elapsed_seconds": time.time() - started,
                        }
                        metrics.update(
                            {
                                f"train/{key}": float(value.item())
                                for key, value in loss_metrics.items()
                            }
                        )
                        if validate:
                            model.eval()
                            total, source_total, local_total, joint_total, count = (
                                0.0,
                                0.0,
                                0.0,
                                0.0,
                                0,
                            )
                            validation_loss_totals: dict[str, float] = {}
                            with torch.inference_mode():
                                for valid_batch in valid_loader:
                                    (
                                        valid_loss,
                                        valid_source,
                                        valid_local,
                                        valid_joint,
                                        valid_loss_metrics,
                                    ) = _run_batch(model, valid_batch, device, args, backward=False)
                                    size = valid_batch[3].numel()
                                    total += float(valid_loss.item()) * size
                                    source_total += float(valid_source.item()) * size
                                    local_total += float(valid_local.item()) * size
                                    joint_total += float(valid_joint.item()) * size
                                    for key, value in valid_loss_metrics.items():
                                        validation_loss_totals[key] = (
                                            validation_loss_totals.get(key, 0.0)
                                            + float(value.item()) * size
                                        )
                                    count += size
                            validation_loss = total / count
                            metrics.update(
                                {
                                    "validation/loss": validation_loss,
                                    "validation/source_accuracy": source_total / count,
                                    "validation/action_accuracy": local_total / count,
                                    "validation/joint_accuracy": joint_total / count,
                                }
                            )
                            metrics.update(
                                {
                                    f"validation/{key}": value / count
                                    for key, value in validation_loss_totals.items()
                                }
                            )
                            if validation_loss < best_loss:
                                best_loss = validation_loss
                                save_policy_checkpoint(
                                    run_dir / "checkpoints" / "policy_best.pt",
                                    model,
                                    args,
                                    epoch=epoch,
                                    step=step,
                                    split_id=split["id"],
                                    selection_metric="validation/loss",
                                    selection_value=best_loss,
                                )
                            if args.eval_enabled:
                                from ahcrl.training import append_evaluation_record

                                from .train_ppo import evaluate_policy

                                eval_args = argparse.Namespace(
                                    env_workers=args.eval_env_workers,
                                    num_envs=args.eval_num_envs,
                                    eval_seed_start=args.eval_seed_start,
                                    eval_seed_num=args.eval_seed_num,
                                    eval_seed_stride=args.eval_seed_stride,
                                    eval_temperature=args.eval_temperature,
                                    eval_fixed_n=args.eval_fixed_n,
                                    eval_fixed_k=args.eval_fixed_k,
                                    eval_fixed_rho=args.eval_fixed_rho,
                                    eval_fixed_beta=args.eval_fixed_beta,
                                    eval_max_operations=args.eval_max_operations,
                                    model_history_length=args.model_history_length,
                                )
                                with torch.autocast(
                                    device.type,
                                    dtype=torch.bfloat16,
                                    enabled=args.precision == "bf16",
                                ):
                                    eval_metrics, eval_result = evaluate_policy(
                                        model.policy, eval_args, device
                                    )
                                metrics.update(eval_metrics)
                                eval_checkpoint = run_dir / "checkpoints" / f"policy_step_{step}.pt"
                                evaluation_config = {
                                    key: value
                                    for key, value in vars(eval_args).items()
                                    if key.startswith("eval_")
                                }
                                score = float(eval_metrics["eval/score_mean"])
                                save_policy_checkpoint(
                                    eval_checkpoint,
                                    model,
                                    args,
                                    epoch=epoch,
                                    step=step,
                                    split_id=split["id"],
                                    selection_metric="eval/score_mean",
                                    selection_value=score,
                                    evaluation=evaluation_config,
                                )
                                if score < best_score:
                                    best_score = score
                                    save_policy_checkpoint(
                                        run_dir / "checkpoints" / "policy_best_score.pt",
                                        model,
                                        args,
                                        epoch=epoch,
                                        step=step,
                                        split_id=split["id"],
                                        selection_metric="eval/score_mean",
                                        selection_value=score,
                                        evaluation=evaluation_config,
                                    )
                                append_evaluation_record(
                                    run_dir,
                                    global_step=step,
                                    update=step,
                                    checkpoint_path=eval_checkpoint,
                                    evaluation_config={
                                        key: getattr(eval_args, key)
                                        for key in (
                                            "eval_seed_start",
                                            "eval_seed_num",
                                            "eval_seed_stride",
                                            "eval_temperature",
                                            "eval_fixed_n",
                                            "eval_fixed_k",
                                            "eval_fixed_rho",
                                            "eval_fixed_beta",
                                            "eval_max_operations",
                                        )
                                    },
                                    result=eval_result,
                                )
                        metrics.update(optimizer_metrics(optimizer))
                        if step % args.log_interval_steps == 0 or validate:
                            print(
                                f"step={step} epoch={epoch} loss={loss.item():.5f}"
                                + (
                                    f" validation_loss={metrics['validation/loss']:.5f}"
                                    if validate
                                    else ""
                                )
                                + (
                                    f" eval_score_mean={metrics['eval/score_mean']:.2f}"
                                    if "eval/score_mean" in metrics
                                    else ""
                                ),
                                flush=True,
                            )
                            if wandb_run is not None:
                                wandb_run.log(metrics, step=step)
                        if reached_max_steps:
                            stop_training = True
                            break
                    if stop_training:
                        break
            finally:
                finish_wandb(wandb_run)
        finally:
            train_data.close()
            valid_data.close()
    finally:
        dataset.close()


if __name__ == "__main__":
    main()
