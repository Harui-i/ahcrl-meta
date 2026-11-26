"""Memory-mapped fixed-paper teacher trajectories; split by complete input seed."""

from __future__ import annotations

import bisect
import mmap
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .encoder import FINISH_ACTION, GROUPS, PAPERS, N

MAGIC = b"A74TD004"
HEADER_BYTES = 32
EPISODE_BYTES = 12 + 2 * N
OBSERVATION_BYTES = GROUPS * PAPERS + GROUPS + 16
SAMPLE_BYTES = OBSERVATION_BYTES + 1 + 2
Example = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class TeacherDataset(Dataset[Example]):
    def __init__(self, path: Path) -> None:
        self.path = path
        self._file = path.open("rb")
        try:
            self._mapping = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            self._read_header()
        except Exception:
            if hasattr(self, "_mapping"):
                self._mapping.close()
            self._file.close()
            raise

    def _read_header(self) -> None:
        data = self._mapping
        if len(data) < HEADER_BYTES or data[:8] != MAGIC:
            raise ValueError("invalid AHC074 teacher header")
        self.design_iterations = int.from_bytes(data[16:24], "little")
        self.design_beam_depth = int.from_bytes(data[24:32], "little")
        if self.design_beam_depth > 4:
            raise ValueError("invalid design search settings")
        count = int.from_bytes(data[8:16], "little")
        self.episodes: list[tuple[int, int, int, int]] = []
        self.starts: list[int] = []
        offset = HEADER_BYTES
        total = 0
        seeds: set[int] = set()
        for _ in range(count):
            if offset + EPISODE_BYTES > len(data):
                raise ValueError("truncated teacher episode")
            seed = int.from_bytes(data[offset : offset + 8], "little")
            samples = int.from_bytes(data[offset + 8 : offset + 12], "little")
            if seed in seeds or samples == 0:
                raise ValueError("duplicate seed or empty teacher episode")
            seeds.add(seed)
            windows = np.frombuffer(data, np.uint8, N, offset + 12).copy()
            flips = np.frombuffer(data, np.uint8, N, offset + 12 + N).copy()
            if not np.array_equal(np.sort(windows), np.arange(N)) or np.any(flips > 1):
                raise ValueError("invalid staircase design")
            start = offset + EPISODE_BYTES
            end = start + samples * SAMPLE_BYTES
            if end > len(data):
                raise ValueError("truncated teacher samples")
            self.starts.append(total)
            self.episodes.append((seed, offset + 12, start, samples))
            total += samples
            offset = end
        if offset != len(data) or not count:
            raise ValueError("empty dataset or trailing teacher bytes")
        self.example_count = total

    def __len__(self) -> int:
        return self.example_count

    def __getitem__(self, index: int) -> Example:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect.bisect_right(self.starts, index) - 1
        _, _, start, _ = self.episodes[episode]
        offset = start + (index - self.starts[episode]) * SAMPLE_BYTES
        size = GROUPS * PAPERS
        order = np.frombuffer(self._mapping, np.uint8, size, offset).copy().reshape(GROUPS, PAPERS)
        target = np.frombuffer(self._mapping, np.uint8, GROUPS, offset + size).copy()
        global_features = np.frombuffer(self._mapping, "<f4", 4, offset + size + GROUPS).copy()
        action = int.from_bytes(
            self._mapping[offset + OBSERVATION_BYTES + 1 : offset + OBSERVATION_BYTES + 3], "little"
        )
        if action > FINISH_ACTION or not np.all(np.sort(order, axis=-1) == np.arange(PAPERS)):
            raise ValueError("invalid teacher action or order")
        if not np.isfinite(global_features).all():
            raise ValueError("invalid teacher global features")
        group = self._mapping[offset + OBSERVATION_BYTES]
        if group >= GROUPS:
            raise ValueError("invalid teacher active group")
        return (
            torch.from_numpy(order),
            torch.from_numpy(target),
            torch.from_numpy(global_features),
            torch.tensor([group], dtype=torch.uint8),
            torch.tensor(action, dtype=torch.int64),
        )

    def close(self) -> None:
        self._mapping.close()
        self._file.close()


class EpisodeSubset(Dataset[Example]):
    """Compact index mapping, without a Python integer for every sample."""

    def __init__(self, dataset: TeacherDataset, episodes: list[int]) -> None:
        self.dataset = dataset
        self.episodes = episodes
        self.starts: list[int] = []
        total = 0
        for episode in episodes:
            self.starts.append(total)
            total += dataset.episodes[episode][3]
        self.example_count = total

    def __len__(self) -> int:
        return self.example_count

    def __getitem__(self, index: int) -> Example:
        if not 0 <= index < len(self):
            raise IndexError(index)
        part = bisect.bisect_right(self.starts, index) - 1
        return self.dataset[self.dataset.starts[self.episodes[part]] + index - self.starts[part]]


def split_episodes(
    dataset: TeacherDataset, fraction: float, seed: int, excluded_seeds: set[int]
) -> tuple[list[int], list[int], list[int]]:
    if not 0 < fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    available, excluded = [], []
    for i, episode in enumerate(dataset.episodes):
        (excluded if episode[0] in excluded_seeds else available).append(i)
    if len(available) < 2:
        raise ValueError("at least two teacher seeds outside evaluation are required")
    random.Random(seed).shuffle(available)
    count = max(1, min(len(available) - 1, round(len(available) * fraction)))
    return available[count:], available[:count], excluded
