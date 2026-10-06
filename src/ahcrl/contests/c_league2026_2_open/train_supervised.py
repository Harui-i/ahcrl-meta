"""Rust teacher dataset を使う C-League A の supervised policy trainer。"""

from __future__ import annotations

import argparse
import bisect
import math
import mmap
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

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

from .encoder import ACTION_COUNT, BOARD_SIZE
from .model import PolicyNetwork

ROOT = Path(__file__).resolve().parents[4]
MAGIC = b"CL2TD001"
HEADER_BYTES = 16
PACKED_BOARD_BYTES = (BOARD_SIZE * BOARD_SIZE + 7) // 8
RECORD_BYTES = PACKED_BOARD_BYTES + 1

DEFAULT_CONFIG: dict[str, Any] = {
    "dataset": ROOT / "contests/c-league2026-2-open/artifacts/teacher/teacher_data.bin",
    "artifact_dir": ROOT / "contests/c-league2026-2-open/artifacts/supervised",
    "epochs": 20,
    "batch_size": 256,
    "log_interval_steps": 100,
    "validation_interval_steps": 1_000,
    "optimizer": "modula",
    "lr": 0.0017157516,
    "weight_decay": 0.0,
    "modula_momentum": 0.95,
    "modula_nesterov": False,
    "modula_diagnostics_interval": 10,
    "modula_initialize": True,
    "modula_project": False,
    "max_grad_norm": 0.5,
    "validation_fraction": 0.1,
    "seed": 0,
    "device": "auto",
    "num_workers": 0,
    "model_channels": 32,
    "model_blocks": 2,
    "wandb_enabled": False,
    "wandb_project": "ahcrl-meta-c_league2026_2_open",
    "wandb_entity": None,
    "wandb_name": None,
    "wandb_mode": "online",
    "wandb_tags": ["c_league2026_2_open", "supervised", "imitation"],
}
RUNTIME_KEYS = {"run_dir"}
WANDB_KEYS = {
    "wandb_enabled",
    "wandb_project",
    "wandb_entity",
    "wandb_name",
    "wandb_mode",
    "wandb_tags",
}


class TeacherDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Memory-mapped bit-packed teacher trajectories, split by episode."""

    def __init__(self, path: Path, episode_indices: list[int] | None = None) -> None:
        self.path = path
        self._file = path.open("rb")
        self._mapping = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        if len(self._mapping) < HEADER_BYTES or self._mapping[:8] != MAGIC:
            raise ValueError(f"invalid teacher dataset header: {path}")
        episode_count = int.from_bytes(self._mapping[8:16], "little")
        episodes: list[tuple[int, int, int, int]] = []
        offset = HEADER_BYTES
        for _ in range(episode_count):
            if offset + 8 + PACKED_BOARD_BYTES + 2 > len(self._mapping):
                raise ValueError(f"truncated teacher dataset episode header: {path}")
            seed = int.from_bytes(self._mapping[offset : offset + 8], "little")
            target_offset = offset + 8
            count_offset = target_offset + PACKED_BOARD_BYTES
            sample_count = int.from_bytes(self._mapping[count_offset : count_offset + 2], "little")
            samples_offset = count_offset + 2
            episode_end = samples_offset + sample_count * RECORD_BYTES
            if episode_end > len(self._mapping):
                raise ValueError(f"truncated teacher dataset samples for seed {seed}")
            episodes.append((seed, target_offset, samples_offset, sample_count))
            offset = episode_end
        if offset != len(self._mapping):
            raise ValueError(f"unexpected trailing bytes in teacher dataset: {path}")
        self.episodes = episodes
        self.episode_indices = (
            list(range(len(episodes))) if episode_indices is None else episode_indices
        )
        self._starts: list[int] = []
        total = 0
        for episode_index in self.episode_indices:
            self._starts.append(total)
            total += episodes[episode_index][3]
        self.example_count = total

    def __len__(self) -> int:
        return self.example_count

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if index < 0:
            index += self.example_count
        if index < 0 or index >= self.example_count:
            raise IndexError(index)
        episode_position = bisect.bisect_right(self._starts, index) - 1
        episode_index = self.episode_indices[episode_position]
        step_index = index - self._starts[episode_position]
        return self.get_episode_item(episode_index, step_index)

    def get_episode_item(
        self, episode_index: int, step_index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seed, target_offset, samples_offset, sample_count = self.episodes[episode_index]
        if step_index < 0 or step_index >= sample_count:
            raise IndexError(step_index)
        target = self._unpack(target_offset).reshape(BOARD_SIZE, BOARD_SIZE)
        sample_offset = samples_offset + step_index * RECORD_BYTES
        occupied = self._unpack(sample_offset).reshape(BOARD_SIZE, BOARD_SIZE)
        action = self._mapping[sample_offset + PACKED_BOARD_BYTES]
        if action >= ACTION_COUNT - 1:
            raise ValueError(f"invalid teacher action {action} for seed {seed}")
        return (
            torch.from_numpy(target),
            torch.from_numpy(occupied),
            torch.tensor(action, dtype=torch.long),
        )

    def _unpack(self, offset: int) -> np.ndarray:
        packed = np.frombuffer(
            self._mapping, dtype=np.uint8, count=PACKED_BOARD_BYTES, offset=offset
        )
        return np.unpackbits(packed, bitorder="little")[: BOARD_SIZE * BOARD_SIZE].copy()

    def close(self) -> None:
        self._mapping.close()
        self._file.close()


def _action_mask(occupied: torch.Tensor) -> torch.Tensor:
    batch_size = occupied.shape[0]
    mask = torch.zeros((batch_size, ACTION_COUNT), dtype=torch.bool, device=occupied.device)
    empty_entrances = torch.cat(
        (
            ~occupied[:, :, 0],
            ~occupied[:, :, BOARD_SIZE - 1],
            ~occupied[:, 0, :],
            ~occupied[:, BOARD_SIZE - 1, :],
        ),
        dim=1,
    )
    mask[:, : ACTION_COUNT - 1] = empty_entrances
    mask[:, ACTION_COUNT - 1] = True
    return mask


def _split_episodes(
    episode_count: int, validation_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    if episode_count < 2:
        raise ValueError("teacher dataset must contain at least two episodes")
    indices = list(range(episode_count))
    random.Random(seed).shuffle(indices)
    validation_count = min(episode_count - 1, max(1, round(episode_count * validation_fraction)))
    return indices[validation_count:], indices[:validation_count]


def _validate_config(config: dict[str, Any]) -> None:
    for key in ("epochs", "batch_size", "model_channels", "model_blocks"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("log_interval_steps", "validation_interval_steps"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if isinstance(config["num_workers"], bool) or not isinstance(config["num_workers"], int):
        raise ValueError("num_workers must be a non-negative integer")
    if config["num_workers"] < 0:
        raise ValueError("num_workers must be a non-negative integer")
    for key in ("lr", "weight_decay"):
        value = config[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{key} must be non-negative")
    if config["lr"] == 0:
        raise ValueError("lr must be positive")
    if config["optimizer"] not in {"modula", "adamw"}:
        raise ValueError("optimizer must be modula or adamw")
    momentum = config["modula_momentum"]
    if (
        isinstance(momentum, bool)
        or not isinstance(momentum, (float, int))
        or not math.isfinite(momentum)
        or not 0.0 <= momentum < 1.0
    ):
        raise ValueError("modula_momentum must be in [0, 1)")
    if (
        isinstance(config["modula_diagnostics_interval"], bool)
        or not isinstance(config["modula_diagnostics_interval"], int)
        or config["modula_diagnostics_interval"] <= 0
    ):
        raise ValueError("modula_diagnostics_interval must be positive")
    if not isinstance(config["modula_nesterov"], bool):
        raise ValueError("modula_nesterov must be boolean")
    if not isinstance(config["modula_initialize"], bool):
        raise ValueError("modula_initialize must be boolean")
    if not isinstance(config["modula_project"], bool):
        raise ValueError("modula_project must be boolean")
    max_grad_norm = config["max_grad_norm"]
    if (
        isinstance(max_grad_norm, bool)
        or not isinstance(max_grad_norm, (int, float))
        or not math.isfinite(max_grad_norm)
        or max_grad_norm <= 0
    ):
        raise ValueError("max_grad_norm must be positive")
    if not isinstance(config["wandb_enabled"], bool):
        raise ValueError("wandb_enabled must be boolean")
    if not isinstance(config["device"], str):
        raise ValueError("device must be a string")
    fraction = config["validation_fraction"]
    if not isinstance(fraction, (float, int)) or not 0.0 < fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if config["wandb_mode"] not in {"online", "offline", "disabled"}:
        raise ValueError("wandb_mode must be online, offline, or disabled")
    if not isinstance(config["wandb_tags"], list) or not all(
        isinstance(tag, str) for tag in config["wandb_tags"]
    ):
        raise ValueError("wandb_tags must be a list of strings")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="教師データでpolicyを教師あり学習する")
    parser.add_argument("--config", type=Path)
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
        elif key == "optimizer":
            parser.add_argument(
                option,
                dest=key,
                choices=("modula", "adamw"),
                default=argparse.SUPPRESS,
            )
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
    config = resolve_config(
        DEFAULT_CONFIG,
        cli_values=cli,
        config_path=config_path,
        resume_dir=None,
        allowed_resume_override_keys=(),
        path_keys=("dataset", "artifact_dir"),
    )
    _validate_config(config)
    return argparse.Namespace(**config)


def _train_batch(
    model: PolicyNetwork,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | list[torch.Tensor],
    device: torch.device,
    optimizer: OptimizerLike,
    master_weights: FP32MasterWeights,
    max_grad_norm: float,
) -> tuple[float, float, int, float]:
    model.train()
    target, occupied, actions = batch
    target = target.to(device=device, dtype=torch.float32)
    occupied = occupied.to(device=device, dtype=torch.float32)
    actions = actions.to(device=device)
    mask = _action_mask(occupied.bool())
    logits = model(target, occupied).float().masked_fill(~mask, -1e9)
    loss = nn.functional.cross_entropy(logits, actions)
    model.zero_grad(set_to_none=True)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    master_weights.copy_gradients_from_model()
    if isinstance(optimizer, HybridModularOptimizer):
        grad_norm = optimizer.validate_gradients()
    else:
        grad_norm = float(nn.utils.clip_grad_norm_(master_weights.parameters, max_grad_norm).item())
    optimizer.step()
    master_weights.copy_master_to_model()
    count = actions.numel()
    return (
        float(loss.detach().item()),
        float((logits.argmax(dim=-1) == actions).float().mean().item()),
        count,
        grad_norm,
    )


def _evaluate(
    model: PolicyNetwork,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[float, float, int]:
    model.eval()
    loss_total = 0.0
    correct = 0
    example_count = 0
    with torch.inference_mode():
        for target, occupied, actions in loader:
            target = target.to(device=device, dtype=torch.float32)
            occupied = occupied.to(device=device, dtype=torch.float32)
            actions = actions.to(device=device)
            mask = _action_mask(occupied.bool())
            logits = model(target, occupied).float().masked_fill(~mask, -1e9)
            loss = nn.functional.cross_entropy(logits, actions)
            count = actions.numel()
            loss_total += float(loss.item()) * count
            correct += int((logits.argmax(dim=-1) == actions).sum().item())
            example_count += count
    if example_count == 0:
        raise ValueError("validation split contains no teacher actions")
    return loss_total / example_count, correct / example_count, example_count


def load_policy_checkpoint(
    path: Path,
    *,
    policy: PolicyNetwork,
    device: torch.device,
    model_channels: int,
    model_blocks: int,
) -> None:
    """Load a supervised policy checkpoint into an identically shaped PPO policy."""
    payload = torch.load(path, map_location=device, weights_only=False)
    if (
        not isinstance(payload, dict)
        or payload.get("format") != "c_league2026_2_supervised_policy_v1"
    ):
        raise ValueError(f"unsupported supervised policy checkpoint: {path}")
    if (
        payload.get("model_channels") != model_channels
        or payload.get("model_blocks") != model_blocks
    ):
        raise ValueError("supervised checkpoint model shape does not match PPO configuration")
    state = payload.get("policy")
    if not isinstance(state, dict):
        raise ValueError("supervised checkpoint is missing policy weights")
    policy.load_state_dict(state, strict=True)


def main() -> None:
    args = parse_args()
    if not args.dataset.is_file():
        raise FileNotFoundError(f"teacher dataset not found: {args.dataset}")
    dataset = TeacherDataset(args.dataset)
    try:
        train_episodes, validation_episodes = _split_episodes(
            len(dataset.episodes), args.validation_fraction, args.seed
        )
        training_data = TeacherDatasetView(dataset, train_episodes)
        validation_data = TeacherDatasetView(dataset, validation_episodes)
        train_loader = DataLoader(
            training_data,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
        )
        validation_loader = DataLoader(
            validation_data,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

        device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu")
            if args.device == "auto"
            else args.device
        )
        torch.manual_seed(args.seed)
        model = PolicyNetwork(args.model_channels, args.model_blocks).to(device)
        learnable_parameters = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        print(f"learnable parameters: {learnable_parameters:,}", flush=True)
        master_weights = FP32MasterWeights(model)
        optimizer = build_optimizer(model=model, master_weights=master_weights, config=vars(args))
        if isinstance(optimizer, HybridModularOptimizer) and args.modula_initialize:
            optimizer.initialize_modular_parameters()
            master_weights.copy_master_to_model()
        run_dir = prepare_run_dir(artifact_dir=args.artifact_dir, resume_dir=None)
        args.run_dir = run_dir
        resolved_config = config_for_save(vars(args), runtime_keys=RUNTIME_KEYS)
        write_config(run_dir, resolved_config)
        wandb_run = None
        started = time.time()
        best_validation_loss = float("inf")
        cumulative_examples = 0
        optimizer_step = 0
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
                resolved_config=resolved_config,
                run_id=None,
                step_metric="optimizer_step",
            )
            for epoch_index in range(args.epochs):
                epoch_started = time.time()
                epoch = epoch_index + 1
                epoch_loss_total = 0.0
                epoch_correct = 0.0
                epoch_examples = 0
                epoch_updates = 0
                window_loss_total = 0.0
                window_correct = 0.0
                window_examples = 0
                window_updates = 0
                window_grad_norm_total = 0.0
                window_train_seconds = 0.0
                last_validation_step = -1

                for batch in train_loader:
                    step_started = time.perf_counter()
                    loss, accuracy, count, grad_norm = _train_batch(
                        model,
                        batch,
                        device,
                        optimizer,
                        master_weights,
                        args.max_grad_norm,
                    )
                    window_train_seconds += time.perf_counter() - step_started
                    optimizer_step += 1
                    cumulative_examples += count
                    epoch_updates += 1
                    epoch_examples += count
                    epoch_loss_total += loss * count
                    epoch_correct += accuracy * count
                    window_updates += 1
                    window_examples += count
                    window_loss_total += loss * count
                    window_correct += accuracy * count
                    window_grad_norm_total += grad_norm

                    is_epoch_end = epoch_updates == len(train_loader)
                    should_validate = (
                        optimizer_step % args.validation_interval_steps == 0 or is_epoch_end
                    )
                    should_log = (
                        optimizer_step % args.log_interval_steps == 0
                        or should_validate
                        or is_epoch_end
                    )
                    validation_metrics: dict[str, float | int] = {}
                    if should_validate:
                        validation_started = time.perf_counter()
                        validation_loss, validation_accuracy, validation_count = _evaluate(
                            model, validation_loader, device
                        )
                        validation_seconds = time.perf_counter() - validation_started
                        validation_metrics = {
                            "validation/loss": validation_loss,
                            "validation/accuracy": validation_accuracy,
                            "summary/validation_examples": validation_count,
                            "timing/validation_seconds": validation_seconds,
                        }
                        last_validation_step = optimizer_step
                        if validation_loss < best_validation_loss:
                            best_validation_loss = validation_loss
                            torch.save(
                                {
                                    "format": "c_league2026_2_supervised_policy_v1",
                                    "model_channels": args.model_channels,
                                    "model_blocks": args.model_blocks,
                                    "policy": model.state_dict(),
                                    "best_validation_loss": best_validation_loss,
                                    "epoch": epoch,
                                    "optimizer_step": optimizer_step,
                                },
                                run_dir / "checkpoints" / "policy_best.pt",
                            )

                    if should_log:
                        metrics: dict[str, float | int] = {
                            "optimizer_step": optimizer_step,
                            "epoch": epoch,
                            "train/loss": window_loss_total / window_examples,
                            "train/accuracy": window_correct / window_examples,
                            "train/grad_norm": window_grad_norm_total / window_updates,
                            "train/window_updates": window_updates,
                            "train/window_examples": window_examples,
                            "train/examples_per_second": window_examples
                            / max(window_train_seconds, 1e-9),
                            "summary/learning_rate": args.lr,
                            "summary/cumulative_examples": cumulative_examples,
                            "timing/elapsed_seconds": time.time() - started,
                        }
                        if is_epoch_end:
                            epoch_seconds = time.time() - epoch_started
                            metrics.update(
                                {
                                    "epoch/train_loss": epoch_loss_total / epoch_examples,
                                    "epoch/train_accuracy": epoch_correct / epoch_examples,
                                    "epoch/train_examples": epoch_examples,
                                    "epoch/updates": epoch_updates,
                                    "timing/epoch_seconds": epoch_seconds,
                                }
                            )
                        metrics.update(validation_metrics)
                        metrics.update(optimizer_metrics(optimizer))
                        validation_suffix = ""
                        if validation_metrics:
                            validation_suffix = (
                                f" validation_loss={validation_metrics['validation/loss']:.5f}"
                                " validation_accuracy="
                                f"{validation_metrics['validation/accuracy']:.4f}"
                            )
                        print(
                            f"step={optimizer_step} epoch={epoch} "
                            f"train_loss={metrics['train/loss']:.5f} "
                            f"train_accuracy={metrics['train/accuracy']:.4f} "
                            f"window_updates={window_updates}{validation_suffix}",
                            flush=True,
                        )
                        if wandb_run is not None:
                            wandb_run.log(metrics, step=optimizer_step)
                        window_loss_total = 0.0
                        window_correct = 0.0
                        window_examples = 0
                        window_updates = 0
                        window_grad_norm_total = 0.0
                        window_train_seconds = 0.0
                if last_validation_step != optimizer_step:
                    raise RuntimeError("final training update was not validated")
            print(f"run_dir={run_dir}", flush=True)
        finally:
            finish_wandb(wandb_run)
    finally:
        dataset.close()


class TeacherDatasetView(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(self, dataset: TeacherDataset, episode_indices: list[int]) -> None:
        self.dataset = dataset
        self.episode_indices = episode_indices
        self.starts: list[int] = []
        total = 0
        for episode_index in episode_indices:
            self.starts.append(total)
            total += dataset.episodes[episode_index][3]
        self.length = total

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if index < 0:
            index += self.length
        if index < 0 or index >= self.length:
            raise IndexError(index)
        episode_position = bisect.bisect_right(self.starts, index) - 1
        episode_index = self.episode_indices[episode_position]
        step_index = index - self.starts[episode_position]
        return self.dataset.get_episode_item(episode_index, step_index)


if __name__ == "__main__":
    main()
