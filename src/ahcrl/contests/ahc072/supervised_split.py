"""Reproducible seed-grouped splits for policy teacher trajectories."""

import hashlib
import json
import random
from pathlib import Path
from typing import Any, cast

from .teacher_data import TeacherDataset


def prepare_split(
    dataset: TeacherDataset,
    dataset_path: Path,
    *,
    fraction: float,
    seed: int,
    excluded_seeds: set[int],
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    episodes = [
        [episode[0], *dimensions, episode[3]]
        for episode, dimensions in zip(dataset.episodes, dataset.dimensions, strict=True)
    ]
    identity = {
        "bytes": dataset_path.stat().st_size,
        "episode_metadata_sha256": hashlib.sha256(json.dumps(episodes).encode()).hexdigest(),
    }
    settings = {
        "validation_fraction": fraction,
        "split_seed": seed,
        "excluded_seeds": sorted(excluded_seeds),
    }
    groups: dict[int, list[int]] = {}
    excluded = []
    for index, episode in enumerate(dataset.episodes):
        episode_seed = episode[0]
        if episode_seed in excluded_seeds:
            excluded.append(index)
        else:
            groups.setdefault(episode_seed, []).append(index)
    if len(groups) < 2:
        raise ValueError("split needs at least two non-excluded teacher seeds")
    if manifest_path is None:
        seeds = sorted(groups)
        random.Random(seed).shuffle(seeds)
        count = min(len(seeds) - 1, max(1, round(len(seeds) * fraction)))
        manifest = {
            "format": "ahc072_supervised_split_v1",
            "dataset": identity,
            "settings": settings,
            "train": [i for s in seeds[count:] for i in groups[s]],
            "validation": [i for s in seeds[:count] for i in groups[s]],
            "excluded": excluded,
        }
    else:
        manifest = json.loads(manifest_path.read_text())
        if (
            not isinstance(manifest, dict)
            or manifest.get("format") != "ahc072_supervised_split_v1"
            or manifest.get("dataset") != identity
            or manifest.get("settings") != settings
        ):
            raise ValueError("split manifest dataset or settings mismatch")
    partitions = [manifest.get(key) for key in ("train", "validation", "excluded")]
    if any(
        not isinstance(ids, list)
        or any(type(i) is not int or not 0 <= i < len(episodes) for i in ids)
        for ids in partitions
    ):
        raise ValueError("invalid split manifest episode indices")
    partitions = cast(list[list[int]], partitions)
    train, validation, removed = partitions
    if sorted(train + validation + removed) != list(range(len(episodes))) or removed != excluded:
        raise ValueError("split manifest partitions must cover each episode exactly once")
    train_seeds = {episodes[i][0] for i in train}
    validation_seeds = {episodes[i][0] for i in validation}
    if train_seeds & validation_seeds:
        raise ValueError("split manifest leaks seeds between training and validation")
    manifest["summary"] = {
        key: {
            "episodes": len(ids),
            "seeds": sorted({episodes[i][0] for i in ids}),
            "actions": sum(episodes[i][3] for i in ids),
        }
        for key, ids in zip(("train", "validation", "excluded"), partitions, strict=True)
    }
    if (
        not manifest["summary"]["train"]["actions"]
        or not manifest["summary"]["validation"]["actions"]
    ):
        raise ValueError("both training and validation need teacher actions")
    manifest["id"] = hashlib.sha256(
        json.dumps({k: v for k, v in manifest.items() if k != "id"}, sort_keys=True).encode()
    ).hexdigest()
    return manifest
