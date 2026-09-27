"""AHC072 Rust teacher trajectories for supervised policy training."""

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

from ahcrl.nn.modula import module_to_modula_graph, validate_modula_graph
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

from .encoder import ACTION_COUNT, ACTIONS_PER_SOURCE, MAX_BOARD_SIZE, MAX_STACK_HEIGHT
from .model import CNN_ARCHITECTURE, TOWER_ATTENTION_ARCHITECTURE, PPOModel

ROOT = Path(__file__).resolve().parents[4]
MAGIC = b"A72TD001"
BOARD_AREA = MAX_BOARD_SIZE * MAX_BOARD_SIZE
STACK_BYTES = BOARD_AREA * MAX_STACK_HEIGHT
EPISODE_HEADER_BYTES = 8 + 2 + 2 * BOARD_AREA + 4
SAMPLE_BYTES = STACK_BYTES + 4
DEFAULT_CONFIG: dict[str, Any] = {
    "dataset": ROOT / "contests/ahc-072/artifacts/teacher/teacher_data.bin",
    "artifact_dir": ROOT / "contests/ahc-072/artifacts/supervised",
    "epochs": 20,
    "batch_size": 64,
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
    "eval_max_operations": 512,
    "eval_num_envs": 64,
    "eval_env_workers": 0,
    "seed": 0,
    "device": "auto",
    "num_workers": 0,
    "optimizer": "modula",
    "lr": 0.3,
    "weight_decay": 0.0,
    "modula_momentum": 0.95,
    "modula_nesterov": True,
    "modula_diagnostics_interval": 10,
    "modula_initialize": True,
    "modula_project": True,
    "max_grad_norm": 0.5,
    "model_channels": 64,
    "model_blocks": 2,
    "model_architecture": CNN_ARCHITECTURE,
    "model_attention_blocks": 2,
    "model_attention_heads": 4,
    "wandb_enabled": False,
    "wandb_project": "ahcrl-meta-ahc072",
    "wandb_entity": None,
    "wandb_name": None,
    "wandb_mode": "online",
    "wandb_tags": ["ahc072", "supervised", "imitation"],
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


class TeacherDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Memory mapped episodes with padded 20x20 observations."""

    def __init__(self, path: Path, episode_indices: list[int] | None = None) -> None:
        self._file = path.open("rb")
        self._mapping = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        if len(self._mapping) < 16 or self._mapping[:8] != MAGIC:
            raise ValueError(f"invalid teacher dataset header: {path}")
        episode_count = int.from_bytes(self._mapping[8:16], "little")
        self.episodes: list[tuple[int, int, int, int]] = []
        offset = 16
        for _ in range(episode_count):
            if offset + EPISODE_HEADER_BYTES > len(self._mapping):
                raise ValueError("truncated teacher episode header")
            seed = int.from_bytes(self._mapping[offset : offset + 8], "little")
            n, k = self._mapping[offset + 8 : offset + 10]
            if not (12 <= n <= 20 and 4 <= k <= 12):
                raise ValueError(f"invalid board dimensions for seed {seed}")
            count = int.from_bytes(
                self._mapping[offset + EPISODE_HEADER_BYTES - 4 : offset + EPISODE_HEADER_BYTES],
                "little",
            )
            samples = offset + EPISODE_HEADER_BYTES
            end = samples + count * SAMPLE_BYTES
            if end > len(self._mapping):
                raise ValueError(f"truncated teacher samples for seed {seed}")
            self.episodes.append((seed, offset + 10, samples, count))
            offset = end
        if offset != len(self._mapping):
            raise ValueError("unexpected trailing bytes in teacher dataset")
        self.episode_indices = (
            list(range(episode_count)) if episode_indices is None else episode_indices
        )
        self._starts: list[int] = []
        total = 0
        for index in self.episode_indices:
            self._starts.append(total)
            total += self.episodes[index][3]
        self.example_count = total

    def __len__(self) -> int:
        return self.example_count

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if index < 0:
            index += self.example_count
        if not 0 <= index < self.example_count:
            raise IndexError(index)
        episode_position = bisect.bisect_right(self._starts, index) - 1
        episode_index = self.episode_indices[episode_position]
        seed, board_offset, samples_offset, _ = self.episodes[episode_index]
        sample_offset = samples_offset + (index - self._starts[episode_position]) * SAMPLE_BYTES
        board = np.frombuffer(
            self._mapping, dtype=np.uint8, count=2 * BOARD_AREA, offset=board_offset
        ).copy()
        stacks = np.frombuffer(
            self._mapping, dtype=np.uint8, count=STACK_BYTES, offset=sample_offset
        ).copy()
        action = int.from_bytes(
            self._mapping[sample_offset + STACK_BYTES : sample_offset + SAMPLE_BYTES], "little"
        )
        if action >= ACTION_COUNT:
            raise ValueError(f"invalid teacher action {action} for seed {seed}")
        return (
            torch.from_numpy(board[:BOARD_AREA].reshape(MAX_BOARD_SIZE, MAX_BOARD_SIZE)),
            torch.from_numpy(board[BOARD_AREA:].reshape(MAX_BOARD_SIZE, MAX_BOARD_SIZE)),
            torch.from_numpy(stacks.reshape(MAX_STACK_HEIGHT, MAX_BOARD_SIZE, MAX_BOARD_SIZE)),
            torch.tensor(action, dtype=torch.long),
        )

    def close(self) -> None:
        self._mapping.close()
        self._file.close()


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


def _split_episodes(count: int, fraction: float, seed: int) -> tuple[list[int], list[int]]:
    if count < 2:
        raise ValueError("teacher dataset needs at least two episodes")
    indices = list(range(count))
    random.Random(seed).shuffle(indices)
    validation_count = min(count - 1, max(1, round(count * fraction)))
    return indices[validation_count:], indices[:validation_count]


class PolicyNetwork(nn.Module):
    def __init__(
        self,
        channels: int,
        blocks: int,
        *,
        architecture: str = CNN_ARCHITECTURE,
        attention_blocks: int = 2,
        attention_heads: int = 4,
    ) -> None:
        super().__init__()
        self.policy = PPOModel(
            architecture=architecture,
            channels=channels,
            spatial_blocks=blocks,
            attention_blocks=attention_blocks,
            attention_heads=attention_heads,
        ).policy
        validate_modula_graph(self.modula_graph())

    def modula_graph(self):
        return module_to_modula_graph(self.policy, "policy")

    def forward(self, floor, nests, stacks, mask, sources):
        return self.policy(floor, nests, stacks, mask, sources)


def _loss_and_accuracy(model: PolicyNetwork, batch, device: torch.device):
    floor, nests, stacks, actions = (value.to(device) for value in batch)
    mask = _action_mask(floor, stacks)
    if not bool(mask.gather(1, actions[:, None]).all().item()):
        raise ValueError("teacher dataset contains an illegal action")
    sources = actions // ACTIONS_PER_SOURCE
    local_actions = actions % ACTIONS_PER_SOURCE
    source_mask = mask.reshape(-1, BOARD_AREA, ACTIONS_PER_SOURCE).any(dim=-1)
    selected_mask = mask.reshape(-1, BOARD_AREA, ACTIONS_PER_SOURCE)[
        torch.arange(actions.shape[0], device=device), sources
    ]
    source_logits, local_logits = model(floor, nests, stacks, mask, sources)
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
    return source_loss + local_loss, source_correct, local_correct, joint_correct


def load_policy_checkpoint(
    path: Path,
    *,
    model: PPOModel,
    device: torch.device,
    model_channels: int,
    model_blocks: int,
    model_architecture: str = CNN_ARCHITECTURE,
    model_attention_blocks: int = 2,
    model_attention_heads: int = 4,
) -> None:
    payload = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") not in {
        "ahc072_supervised_policy_v1",
        "ahc072_supervised_policy_v2",
    }:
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
    if payload["format"] == "ahc072_supervised_policy_v2" and (
        payload.get("model_attention_blocks") != model_attention_blocks
        or payload.get("model_attention_heads") != model_attention_heads
    ):
        raise ValueError("supervised checkpoint attention shape does not match PPO configuration")
    if not isinstance(payload.get("policy"), dict):
        raise ValueError("supervised checkpoint is missing policy weights")
    model.policy.load_state_dict(payload["policy"], strict=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AHC072 policy from Rust teacher data")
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
    config = resolve_config(
        DEFAULT_CONFIG,
        cli_values=cli,
        config_path=cli.pop("config", None),
        resume_dir=None,
        allowed_resume_override_keys=(),
        path_keys=("dataset", "artifact_dir"),
    )
    for key in (
        "epochs",
        "batch_size",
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
        if not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be positive")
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
    if config["model_architecture"] not in {CNN_ARCHITECTURE, TOWER_ATTENTION_ARCHITECTURE}:
        raise ValueError("unsupported AHC072 model architecture")
    if config["model_architecture"] == TOWER_ATTENTION_ARCHITECTURE and (
        config["model_channels"] % config["model_attention_heads"]
    ):
        raise ValueError("attention heads must divide channels")
    if not math.isfinite(config["lr"]) or config["lr"] <= 0:
        raise ValueError("lr must be positive and finite")
    return argparse.Namespace(**config)


def main() -> None:
    args = parse_args()
    if not args.dataset.is_file():
        raise FileNotFoundError(args.dataset)
    dataset = TeacherDataset(args.dataset)
    try:
        train_ids, valid_ids = _split_episodes(
            len(dataset.episodes), args.validation_fraction, args.seed
        )
        train_data = TeacherDataset(args.dataset, train_ids)
        valid_data = TeacherDataset(args.dataset, valid_ids)
        try:
            if len(train_data) == 0 or len(valid_data) == 0:
                raise ValueError("both training and validation need teacher actions")
            train_loader = DataLoader(
                train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
            )
            valid_loader = DataLoader(
                valid_data, batch_size=args.batch_size, num_workers=args.num_workers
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
            ).to(device)
            master = FP32MasterWeights(model)
            optimizer: OptimizerLike = build_optimizer(
                model=model, master_weights=master, config=vars(args)
            )
            if isinstance(optimizer, HybridModularOptimizer) and args.modula_initialize:
                optimizer.initialize_modular_parameters()
                master.copy_master_to_model()
            run_dir = prepare_run_dir(artifact_dir=args.artifact_dir, resume_dir=None)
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
            step = 0
            started = time.time()
            try:
                for epoch in range(1, args.epochs + 1):
                    for batch_index, batch in enumerate(train_loader):
                        model.train()
                        loss, source_accuracy, local_accuracy, joint_accuracy = _loss_and_accuracy(
                            model, batch, device
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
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
                        is_epoch_end = batch_index + 1 == len(train_loader)
                        validate = step % args.validation_interval_steps == 0 or is_epoch_end
                        metrics: dict[str, float | int] = {
                            "optimizer_step": step,
                            "epoch": epoch,
                            "train/loss": float(loss.item()),
                            "train/source_accuracy": float(source_accuracy.item()),
                            "train/action_accuracy": float(local_accuracy.item()),
                            "train/joint_accuracy": float(joint_accuracy.item()),
                            "train/grad_norm": grad_norm,
                            "timing/elapsed_seconds": time.time() - started,
                        }
                        if validate:
                            model.eval()
                            total, source_total, local_total, joint_total, count = (
                                0.0,
                                0.0,
                                0.0,
                                0.0,
                                0,
                            )
                            with torch.inference_mode():
                                for valid_batch in valid_loader:
                                    valid_loss, valid_source, valid_local, valid_joint = (
                                        _loss_and_accuracy(model, valid_batch, device)
                                    )
                                    size = valid_batch[-1].numel()
                                    total += float(valid_loss.item()) * size
                                    source_total += float(valid_source.item()) * size
                                    local_total += float(valid_local.item()) * size
                                    joint_total += float(valid_joint.item()) * size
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
                            if validation_loss < best_loss:
                                best_loss = validation_loss
                                torch.save(
                                    {
                                        "format": "ahc072_supervised_policy_v2",
                                        "model_channels": args.model_channels,
                                        "model_blocks": args.model_blocks,
                                        "model_architecture": args.model_architecture,
                                        "model_attention_blocks": args.model_attention_blocks,
                                        "model_attention_heads": args.model_attention_heads,
                                        "policy": model.policy.state_dict(),
                                        "best_validation_loss": best_loss,
                                        "epoch": epoch,
                                        "optimizer_step": step,
                                    },
                                    run_dir / "checkpoints" / "policy_best.pt",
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
                                )
                                eval_metrics, eval_result = evaluate_policy(
                                    model.policy, eval_args, device
                                )
                                metrics.update(eval_metrics)
                                eval_checkpoint = run_dir / "checkpoints" / f"policy_step_{step}.pt"
                                torch.save(
                                    {
                                        "format": "ahc072_supervised_policy_v2",
                                        "model_channels": args.model_channels,
                                        "model_blocks": args.model_blocks,
                                        "model_architecture": args.model_architecture,
                                        "model_attention_blocks": args.model_attention_blocks,
                                        "model_attention_heads": args.model_attention_heads,
                                        "policy": model.policy.state_dict(),
                                        "epoch": epoch,
                                        "optimizer_step": step,
                                    },
                                    eval_checkpoint,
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
            finally:
                finish_wandb(wandb_run)
        finally:
            train_data.close()
            valid_data.close()
    finally:
        dataset.close()


if __name__ == "__main__":
    main()
