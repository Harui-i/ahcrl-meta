"""Feature targets, readouts, and metrics for AHC072 encoder experiments."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from ahcrl.nn.fusion_blocks import UnitGELU
from ahcrl.nn.modula import (
    ModulaGraphNode,
    ModularLinear,
    ModularReadoutLinear,
    ModularSequential,
    module_to_modula_graph,
)

from .encoder import MAX_BOARD_SIZE, MAX_COLORS
from .model import _BoardEncoder, _TowerAttentionStack
from .route_labels import ROUTE_CLASSES, RouteLabels
from .teacher_data import EPISODE_HEADER_BYTES, SAMPLE_BYTES, TeacherDataset, _split_episodes

TASK_CLASSES = {"terrain": 14, "height": 9, "top": 12, "bottom": 12, "color_count": 9}
CLASSIFICATION_TASKS = tuple(TASK_CLASSES)
TASK_CLASSES.update({"route_distance": ROUTE_CLASSES, "route_first": 32})
IGNORE = -100
ENCODER_FORMAT = "ahc072_encoder_supervised_v1"
ENCODER_KEYS = (
    "model_channels",
    "model_blocks",
    "model_pooling",
    "model_top_passthrough",
    "model_bottom_passthrough",
    "model_height_input",
    "model_occupied_input",
    "model_sequence_blocks",
    "model_context",
    "model_attention_blocks",
    "model_attention_heads",
    "model_attention_scaling",
)


class EncoderDataset(Dataset[dict[str, torch.Tensor]]):
    """Reuse teacher snapshots and expose N/K independently of policy actions."""

    def __init__(
        self,
        data: TeacherDataset,
        routes: RouteLabels | None = None,
        seeds: list[int] | None = None,
    ) -> None:
        self.data = data
        self.routes = routes
        self.selected = routes.select(data, seeds or []) if routes is not None else None

    def __len__(self) -> int:
        return len(self.selected) if self.selected is not None else len(self.data)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        record = None
        if self.routes is not None and self.selected is not None:
            record = self.routes.records[self.selected[index]]
            index = int(record["index"])
        episode, _ = self.data.locate(index)
        floor, nests, stacks, _ = self.data[index]
        n, k = self.data.dimensions[episode]
        result = {
            "floor": floor,
            "nests": nests,
            "stacks": stacks,
            "n": torch.tensor(n),
            "k": torch.tensor(k),
        }
        if record is not None:
            distance = torch.from_numpy(record["distance"].astype(np.int64))
            result["route_distance"] = distance.masked_fill(distance.eq(65535), IGNORE)
            result["route_first_bits"] = torch.from_numpy(record["first"].astype(np.int64))
        return result


def build_targets(batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Flatten cells; exclude padding, walls, empty towers and nonexistent colors."""
    floor, nests, stacks = (batch[key].long() for key in ("floor", "nests", "stacks"))
    n, k = batch["n"], batch["k"]
    coords = torch.arange(MAX_BOARD_SIZE, device=floor.device)
    inside = (coords[None, :, None] < n[:, None, None]) & (coords[None, None, :] < n[:, None, None])
    valid_floor = inside & floor.bool()
    heights = stacks.ne(0).sum(dim=1)
    occupied = valid_floor & heights.gt(0)
    terrain = torch.where(floor.bool(), torch.where(nests.gt(0), nests + 1, 1), 0)
    top = stacks.gather(1, (heights - 1).clamp_min(0)[:, None]).squeeze(1) - 1
    colors = torch.arange(1, MAX_COLORS + 1, device=floor.device)
    counts = stacks[:, :, :, :, None].eq(colors).sum(dim=1)
    count_mask = valid_floor[:, :, :, None] & (
        colors[None, None, None, :] <= k[:, None, None, None]
    )
    result = {
        "terrain": terrain.masked_fill(~inside, IGNORE).flatten(1),
        "height": heights.masked_fill(~valid_floor, IGNORE).flatten(1),
        "top": top.masked_fill(~occupied, IGNORE).flatten(1),
        "bottom": (stacks[:, 0] - 1).masked_fill(~occupied, IGNORE).flatten(1),
        "color_count": counts.masked_fill(~count_mask, IGNORE).flatten(1, 2),
    }
    if "route_distance" in batch:
        result["route_distance"] = batch["route_distance"].long()
        bits = batch["route_first_bits"].long()
        shifts = torch.arange(32, device=bits.device)
        first = ((bits[..., None] >> shifts) & 1).long()
        result["route_first"] = first.masked_fill(bits.eq(0)[..., None], IGNORE)
    return result


def split_seeds(data: TeacherDataset, fraction: float, seed: int) -> dict[str, list[int]]:
    """Preserve the old 90/10 split, then halve its held-out seeds."""
    seeds = list(dict.fromkeys(episode[0] for episode in data.episodes))
    if len(seeds) < 3:
        raise ValueError("encoder experiments need at least three distinct input seeds")
    train, held = _split_episodes(len(seeds), fraction, seed)
    if len(held) < 2:
        # Small fixtures still need distinct validation and test episodes.
        held.append(train.pop())
    midpoint = max(1, len(held) // 2)
    return {
        "train": [seeds[i] for i in train],
        "validation": [seeds[i] for i in held[:midpoint]],
        "test": [seeds[i] for i in held[midpoint:]],
    }


def episode_indices(data: TeacherDataset, seeds: list[int]) -> list[int]:
    selected = set(seeds)
    return [i for i, episode in enumerate(data.episodes) if episode[0] in selected]


def dataset_info(data: TeacherDataset, path: Path) -> dict[str, Any]:
    """Fingerprint episode metadata and boundary samples without reading gigabytes."""
    digest = hashlib.sha256()
    for _, board, samples, count in data.episodes:
        digest.update(data._mapping[board - 10 : samples])
        if count:
            digest.update(data._mapping[samples : samples + SAMPLE_BYTES])
            last = samples + (count - 1) * SAMPLE_BYTES
            digest.update(data._mapping[last : last + SAMPLE_BYTES])
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "episodes": len(data.episodes),
        "samples": len(data),
        "fingerprint": digest.hexdigest(),
        "fingerprint_method": "episode_headers_and_first_last_samples_sha256",
        "episode_header_bytes": EPISODE_HEADER_BYTES,
    }


def check_probe_split(
    checkpoint: Path,
    split: dict[str, list[int]],
    dataset: Path,
    *,
    source_config: Path | None = None,
    source_split: Path | None = None,
) -> dict[str, Any]:
    """Reject evaluation on any seed used to train the source encoder."""
    run_dir = checkpoint.parent.parent
    source_config = source_config or run_dir / "config.json"
    if source_split is not None:
        manifest = json.loads(source_split.read_text())
        training = set(manifest["train"])
        provenance = {"source_split": str(source_split.resolve())}
    else:
        if not source_config.exists():
            raise ValueError("probe requires source config.json or --source-split")
        config = json.loads(source_config.read_text())
        if config.get("learning_mode") == "probe":
            raise ValueError("a probe checkpoint requires an explicit original --source-split")
        if config.get("learning_mode") == "direct":
            manifest_path = run_dir / "split.json"
            if not manifest_path.exists():
                raise ValueError("source encoder run is missing split.json")
            training = set(json.loads(manifest_path.read_text())["train"])
        else:
            source_dataset = Path(config.get("dataset", ""))
            if not source_dataset.is_file():
                raise ValueError("source dataset is unavailable; supply --source-split")
            original = TeacherDataset(source_dataset)
            try:
                train, _ = _split_episodes(
                    len(original.episodes),
                    float(config.get("validation_fraction", 0.1)),
                    int(config.get("seed", 0)),
                )
                training = {original.episodes[i][0] for i in train}
            finally:
                original.close()
        provenance = {"source_config": str(source_config.resolve())}
    overlap = training.intersection(split["validation"] + split["test"])
    if overlap:
        raise ValueError(f"probe evaluation overlaps source training seeds: {sorted(overlap)[:10]}")
    return provenance | {
        "source_training_seeds": sorted(training),
        "dataset": str(dataset.resolve()),
    }


class _AttentionBoardEncoder(_BoardEncoder):
    """Global attention after CNN features; shares Modula-aware PPO attention blocks."""

    def __init__(
        self, *args, attention_blocks: int, attention_heads: int, attention_scaling: str, **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        self.context = _TowerAttentionStack(
            args[0], attention_blocks, attention_heads, attention_scaling
        )

    def forward_features(self, floor, nests, stacks, *, stage="spatial", action_mask=None):
        features, heights, valid = super().forward_features(
            floor, nests, stacks, stage=stage, action_mask=action_mask
        )
        if stage == "spatial":
            features = self.context(features, valid.flatten(1).bool())
        return features, heights, valid

    def modula_node(self, prefix: str = "") -> ModulaGraphNode:
        return ModulaGraphNode(
            "sequence",
            (
                super().modula_node(prefix),
                module_to_modula_graph(self.context, f"{prefix}.context" if prefix else "context"),
            ),
        )


class EncoderNetwork(nn.Module):
    """One readout stage with independent linear or MLP task heads."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        self.stage = str(config["feature_stage"])
        self.frozen = config["learning_mode"] == "probe"
        self.tasks = tuple(config["tasks"])
        if self.stage == "tower":
            self.tasks = tuple(task for task in self.tasks if task != "terrain")
        if not self.tasks:
            raise ValueError("no supported tasks at the selected feature stage")
        attention = config.get("model_context", "none") == "attention"
        if attention and self.stage != "spatial":
            raise ValueError("attention context requires spatial feature stage")
        encoder_type = _AttentionBoardEncoder if attention else _BoardEncoder
        extra = (
            {
                "attention_blocks": int(config["model_attention_blocks"]),
                "attention_heads": int(config["model_attention_heads"]),
                "attention_scaling": str(config.get("model_attention_scaling", "inverse_dim")),
            }
            if attention
            else {}
        )
        self.encoder = encoder_type(
            int(config["model_channels"]),
            int(config["model_blocks"]),
            pooling=str(config["model_pooling"]),
            top_passthrough=bool(config["model_top_passthrough"]),
            bottom_passthrough=bool(config["model_bottom_passthrough"]),
            height_input=bool(config["model_height_input"]),
            occupied_input=bool(config["model_occupied_input"]),
            sequence_blocks=int(config["model_sequence_blocks"]),
            **extra,
        )
        checkpoint = config.get("encoder_checkpoint")
        if self.frozen:
            if checkpoint is None:
                raise ValueError("probe requires --encoder-checkpoint")
            self._load_encoder(Path(checkpoint), config)
        self.encoder.retain_feature_stage(self.stage)
        if self.frozen:
            self.encoder.requires_grad_(False)
            self.encoder.eval()
        width = (
            self.encoder.tower_channels if self.stage == "tower" else int(config["model_channels"])
        )
        self.heads = nn.ModuleDict()
        for task in self.tasks:
            outputs = TASK_CLASSES[task] * (MAX_COLORS if task == "color_count" else 1)
            head: nn.Module = ModularReadoutLinear(width, outputs)
            if config["head"] == "mlp":
                head = ModularSequential(
                    ModularLinear(width, int(config["head_hidden"])),
                    UnitGELU(),
                    ModularReadoutLinear(int(config["head_hidden"]), outputs),
                )
            self.heads[task] = head

    def _load_encoder(self, path: Path, config: Mapping[str, Any]) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise ValueError("invalid encoder checkpoint")
        if payload.get("format") == ENCODER_FORMAT:
            if payload.get("feature_stage") != "spatial":
                raise ValueError("source encoder checkpoint must contain the full spatial encoder")
            stored_config = dict(payload.get("encoder_config", {}))
            stored_config.setdefault("model_attention_scaling", "inverse_dim")
            if stored_config != {key: config[key] for key in ENCODER_KEYS}:
                raise ValueError("checkpoint encoder configuration mismatch")
            state = {
                key.removeprefix("encoder."): value
                for key, value in payload["model"].items()
                if key.startswith("encoder.")
            }
        elif payload.get("format") in {
            "ahc072_supervised_policy_v1",
            "ahc072_supervised_policy_v2",
        }:
            expected = {
                "model_channels": payload.get("model_channels"),
                "model_blocks": payload.get("model_blocks"),
                "model_pooling": "mean+max",
                "model_top_passthrough": True,
                "model_bottom_passthrough": False,
                "model_height_input": True,
                "model_occupied_input": True,
                "model_sequence_blocks": 2,
                "model_context": "none",
                "model_attention_blocks": 2,
                "model_attention_heads": 4,
                "model_attention_scaling": "inverse_dim",
            }
            if expected != {key: config[key] for key in ENCODER_KEYS}:
                raise ValueError("checkpoint encoder configuration mismatch")
            state = {
                key.removeprefix("encoder."): value
                for key, value in payload["policy"].items()
                if key.startswith("encoder.")
            }
        else:
            raise ValueError("unsupported encoder checkpoint format")
        self.encoder.load_state_dict(state, strict=True)

    def train(self, mode: bool = True) -> EncoderNetwork:
        super().train(mode)
        if self.frozen:
            self.encoder.eval()
        return self

    def modula_graph(self) -> ModulaGraphNode:
        heads = ModulaGraphNode(
            "parallel",
            tuple(
                module_to_modula_graph(head, f"heads.{name}") for name, head in self.heads.items()
            ),
        )
        if self.frozen:
            return heads
        return ModulaGraphNode("sequence", (module_to_modula_graph(self.encoder, "encoder"), heads))

    def forward(self, floor, nests, stacks) -> dict[str, torch.Tensor]:
        if self.frozen:
            with torch.no_grad():
                features, _, _ = self.encoder.forward_features(
                    floor, nests, stacks, stage=self.stage
                )
        else:
            features, _, _ = self.encoder.forward_features(floor, nests, stacks, stage=self.stage)
        outputs = {task: self.heads[task](features) for task in self.tasks}
        if "color_count" in outputs:
            outputs["color_count"] = outputs["color_count"].reshape(
                *features.shape[:2], MAX_COLORS, TASK_CLASSES["color_count"]
            )
        return outputs


def task_losses(
    outputs: Mapping[str, torch.Tensor], targets: Mapping[str, torch.Tensor]
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    elements = {}
    means = []
    for task, logits in outputs.items():
        labels = targets[task]
        if task == "route_first":
            valid = labels[..., 0].ne(IGNORE)
            allowed = labels.eq(1)
            # Ignore empty/no-route cells without ever evaluating logsumexp(-inf,...).
            safe = allowed | ~valid[..., None]
            loss = (
                torch.logsumexp(logits, dim=-1)
                - torch.logsumexp(logits.masked_fill(~safe, -torch.inf), dim=-1)
            ).masked_fill(~valid, 0)
            elements[task] = loss
            if bool(valid.any().item()):
                means.append(loss.sum() / valid.sum())
            continue
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, TASK_CLASSES[task]),
            labels.reshape(-1),
            ignore_index=IGNORE,
            reduction="none",
        ).reshape_as(labels)
        elements[task] = loss
        mask = labels.ne(IGNORE)
        if bool(mask.any().item()):
            means.append(loss.sum() / mask.sum())
    total = (
        torch.stack(means).mean()
        if means
        else torch.stack([value.sum() * 0 for value in outputs.values()]).sum()
    )
    return total, elements


class FeatureMetrics:
    """Count-weighted losses and confusion matrices, including rare-height subsets."""

    def __init__(self, tasks: tuple[str, ...]) -> None:
        self.tasks = tasks
        self.confusion = {
            task: np.zeros((classes, classes), dtype=np.int64)
            for task in tasks
            if task != "route_first"
            for classes in [TASK_CLASSES[task]]
        }
        self.by_height = {
            task: np.zeros((9, classes, classes), dtype=np.int64)
            for task in tasks
            if task != "route_first"
            for classes in [TASK_CLASSES[task]]
        }
        self.by_color = np.zeros((12, 9, 9), dtype=np.int64)
        self.loss_sums = dict.fromkeys(tasks, 0.0)
        self.first_counts = np.zeros(
            (9, 4), dtype=np.int64
        )  # count, correct, ambiguous, direction correct

    def update(self, outputs, targets, elements, stacks: torch.Tensor) -> None:
        heights = stacks.ne(0).sum(dim=1).flatten(1).cpu().numpy()
        for task in self.tasks:
            labels = targets[task].detach().cpu().numpy()
            predictions = outputs[task].detach().argmax(dim=-1).cpu().numpy()
            mask = labels != IGNORE
            if task == "route_first":
                valid = mask[..., 0]
                correct = np.take_along_axis(labels, predictions[..., None], axis=-1)[..., 0] == 1
                ambiguous = (labels == 1).sum(axis=-1) > 1
                directions = labels == 1
                directions = directions.reshape(*predictions.shape, 4, 8).any(axis=-1)
                direction_correct = np.take_along_axis(
                    directions, (predictions // 8)[..., None], axis=-1
                )[..., 0]
                for i, values in enumerate(
                    (np.ones_like(correct), correct, ambiguous, direction_correct)
                ):
                    self.first_counts[:, i] += np.bincount(
                        heights[valid], weights=values[valid], minlength=9
                    ).astype(np.int64)
                self.loss_sums[task] += float(elements[task].detach().sum().item())
                continue
            c = TASK_CLASSES[task]
            codes = c * labels[mask] + predictions[mask]
            self.confusion[task] += np.bincount(codes, minlength=c * c).reshape(c, c)
            h = (
                np.broadcast_to(heights[..., None], labels.shape)
                if task == "color_count"
                else heights
            )
            self.by_height[task] += np.bincount(
                h[mask] * c * c + codes, minlength=9 * c * c
            ).reshape(9, c, c)
            if task == "color_count":
                colors = np.broadcast_to(np.arange(12), labels.shape)
                self.by_color += np.bincount(
                    colors[mask] * c * c + codes, minlength=12 * c * c
                ).reshape(12, c, c)
            self.loss_sums[task] += float(elements[task].detach().sum().item())

    @staticmethod
    def summarize_matrix(matrix: np.ndarray) -> dict[str, Any]:
        support = matrix.sum(axis=1)
        recalls = [
            float(matrix[i, i] / count) if count else None for i, count in enumerate(support)
        ]
        count = int(support.sum())
        observed = [value for value in recalls if value is not None]
        return {
            "count": count,
            "accuracy": float(matrix.trace() / count) if count else None,
            "macro_recall": float(np.mean(observed)) if observed else None,
            "class_counts": support.tolist(),
            "class_recall": recalls,
            "confusion_matrix": matrix.tolist(),
        }

    def result(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        losses = []
        for task in self.tasks:
            if task == "route_first":

                def summarize_first(counts):
                    count, correct, ambiguous, direction_correct = (int(value) for value in counts)
                    return {
                        "count": count,
                        "accuracy": correct / count if count else None,
                        "multiple_optimal_fraction": ambiguous / count if count else None,
                        "direction_accuracy": direction_correct / count if count else None,
                    }

                metrics = summarize_first(self.first_counts.sum(axis=0))
                metrics["loss"] = (
                    self.loss_sums[task] / metrics["count"] if metrics["count"] else None
                )
                metrics["by_height"] = [summarize_first(row) for row in self.first_counts]
                metrics["height_ge_2"] = summarize_first(self.first_counts[2:].sum(axis=0))
                if metrics["loss"] is not None:
                    losses.append(metrics["loss"])
                result[task] = metrics
                continue
            metrics = self.summarize_matrix(self.confusion[task])
            metrics["loss"] = self.loss_sums[task] / metrics["count"] if metrics["count"] else None
            if metrics["loss"] is not None:
                losses.append(metrics["loss"])
            metrics["by_height"] = [
                self.summarize_matrix(matrix) for matrix in self.by_height[task]
            ]
            if task in {"top", "bottom", "route_distance"}:
                metrics["height_ge_2"] = self.summarize_matrix(self.by_height[task][2:].sum(axis=0))
            if task == "color_count":
                positive = self.confusion[task].copy()
                positive[0] = 0
                metrics["positive"] = self.summarize_matrix(positive)
                metrics["by_color"] = [self.summarize_matrix(matrix) for matrix in self.by_color]
            if task == "route_distance":
                matrix = self.confusion[task]
                reachable = int(matrix[:400].sum())
                metrics["reachable_mae"] = (
                    float(
                        (
                            matrix[:400] * np.abs(np.arange(400)[:, None] - np.arange(401)[None, :])
                        ).sum()
                        / reachable
                    )
                    if reachable
                    else None
                )
                metrics["unreachable_count"] = int(matrix[400].sum())
                metrics["unreachable_recall"] = metrics["class_recall"][400]
                for item in [metrics, metrics["height_ge_2"], *metrics["by_height"]]:
                    item.pop("confusion_matrix", None)
            result[task] = metrics
        result["loss"] = float(np.mean(losses)) if losses else None
        return result


def flat_metrics(prefix: str, result: Mapping[str, Any]) -> dict[str, float]:
    """Flatten scalar diagnostics; full matrices remain in the JSON artifacts."""
    flat: dict[str, float] = {}
    for key, value in result.items():
        name = f"{prefix}/{key}"
        if key == "confusion_matrix":
            continue
        if isinstance(value, dict):
            flat.update(flat_metrics(name, value))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                if isinstance(item, dict):
                    flat.update(flat_metrics(f"{name}/{index}", item))
                elif isinstance(item, (float, int)):
                    flat[f"{name}/{index}"] = float(item)
        elif isinstance(value, (float, int)):
            flat[name] = float(value)
    return flat
