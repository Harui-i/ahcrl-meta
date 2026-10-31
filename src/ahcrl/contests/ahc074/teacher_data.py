"""Memory-mapped fixed-paper teacher trajectories; split by complete input seed."""

from __future__ import annotations

import bisect
import mmap
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .encoder import PAPER_IDS, K, N, compact_observation, local_action

MAGIC = b"A74TD001"
HEADER_BYTES = 17
EPISODE_BYTES = 12 + K * N
SAMPLE_BYTES = K + N + 16 + 4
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
        if len(data) < HEADER_BYTES or data[:8] != MAGIC or data[16] not in (0, 1):
            raise ValueError("invalid AHC074 teacher header")
        self.paper_design = ("basic", "frequent_four")[data[16]]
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
        self._papers = []
        for _, plates_offset, _, _ in self.episodes:
            plates = np.frombuffer(data, np.uint8, K * N, plates_offset).reshape(K, N)
            codes, _, _ = compact_observation(plates, np.arange(K), np.zeros(N, dtype=np.uint8))
            self._papers.append(codes)

    def __len__(self) -> int:
        return self.example_count

    def raw_sample(self, index: int) -> Example:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect.bisect_right(self.starts, index) - 1
        _, plates_offset, start, _ = self.episodes[episode]
        offset = start + (index - self.starts[episode]) * SAMPLE_BYTES
        plates = np.frombuffer(self._mapping, np.uint8, K * N, plates_offset).copy().reshape(K, N)
        positions = np.frombuffer(self._mapping, np.uint8, K, offset).astype(np.int64)
        target = np.frombuffer(self._mapping, np.uint8, N, offset + K).copy()
        global_features = np.frombuffer(self._mapping, "<f4", 4, offset + K + N).copy()
        action = int.from_bytes(
            self._mapping[offset + SAMPLE_BYTES - 4 : offset + SAMPLE_BYTES], "little"
        )
        if action > K * K or np.any(plates > 2) or np.any(target > 1):
            raise ValueError("invalid teacher observation or action")
        if not np.array_equal(np.sort(positions), np.arange(K)):
            raise ValueError("teacher positions are not a permutation")
        if not np.isfinite(global_features).all():
            raise ValueError("nonfinite teacher global features")
        return (
            torch.from_numpy(plates),
            torch.from_numpy(positions),
            torch.from_numpy(target),
            torch.from_numpy(global_features),
            torch.tensor(action, dtype=torch.int64),
        )

    def __getitem__(self, index: int) -> Example:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect.bisect_right(self.starts, index) - 1
        _, _, start, _ = self.episodes[episode]
        offset = start + (index - self.starts[episode]) * SAMPLE_BYTES
        positions = np.frombuffer(self._mapping, np.uint8, K, offset).astype(np.int64)
        target = np.frombuffer(self._mapping, np.uint8, N, offset + K)
        global_features = np.frombuffer(self._mapping, "<f4", 4, offset + K + N).copy()
        raw = int.from_bytes(
            self._mapping[offset + SAMPLE_BYTES - 4 : offset + SAMPLE_BYTES], "little"
        )
        if raw > K * K or not np.array_equal(np.sort(positions), np.arange(K)):
            raise ValueError("invalid teacher action or positions")
        if np.any(target > 1) or not np.isfinite(global_features).all():
            raise ValueError("invalid teacher target or global features")
        order = np.argsort(positions[PAPER_IDS], axis=-1).astype(np.uint8)
        packed_target = (target.reshape(16, 4) * (1 << np.arange(4))).sum(-1).astype(np.uint8)
        return (
            torch.from_numpy(self._papers[episode].copy()),
            torch.from_numpy(order),
            torch.from_numpy(packed_target),
            torch.from_numpy(global_features),
            torch.tensor(local_action(raw, positions), dtype=torch.int64),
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
