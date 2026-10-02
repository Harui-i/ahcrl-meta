"""Shared, memory-mapped AHC072 teacher observations."""

from __future__ import annotations

import bisect
import mmap
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .encoder import ACTION_COUNT, MAX_BOARD_SIZE, MAX_STACK_HEIGHT

MAGIC = b"A72TD001"
BOARD_AREA = MAX_BOARD_SIZE * MAX_BOARD_SIZE
STACK_BYTES = BOARD_AREA * MAX_STACK_HEIGHT
EPISODE_HEADER_BYTES = 8 + 2 + 2 * BOARD_AREA + 4
SAMPLE_BYTES = STACK_BYTES + 4


class TeacherDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Memory mapped episodes with padded 20x20 observations."""

    def __init__(self, path: Path, episode_indices: list[int] | None = None) -> None:
        self._file = path.open("rb")
        self._mapping = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        if len(self._mapping) < 16 or self._mapping[:8] != MAGIC:
            raise ValueError(f"invalid teacher dataset header: {path}")
        episode_count = int.from_bytes(self._mapping[8:16], "little")
        self.episodes: list[tuple[int, int, int, int]] = []
        self.dimensions: list[tuple[int, int]] = []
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
            self.dimensions.append((n, k))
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
        episode_index, sample_offset = self.locate(index)
        seed, board_offset, _, _ = self.episodes[episode_index]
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

    def locate(self, index: int) -> tuple[int, int]:
        """Return the episode index and byte offset of a sample."""
        if index < 0:
            index += self.example_count
        if not 0 <= index < self.example_count:
            raise IndexError(index)
        episode_position = bisect.bisect_right(self._starts, index) - 1
        episode_index = self.episode_indices[episode_position]
        samples_offset = self.episodes[episode_index][2]
        sample_offset = samples_offset + (index - self._starts[episode_position]) * SAMPLE_BYTES
        return episode_index, sample_offset

    def action_history(self, index: int, length: int) -> torch.Tensor:
        """Return prior episode actions, newest first, padded with -1."""
        if length < 0:
            raise ValueError("history length must be nonnegative")
        episode_index, sample_offset = self.locate(index)
        _, _, samples_offset, _ = self.episodes[episode_index]
        position = (sample_offset - samples_offset) // SAMPLE_BYTES
        actions = []
        for distance in range(1, length + 1):
            prior_position = position - distance
            if prior_position < 0:
                actions.append(-1)
                continue
            action_offset = samples_offset + prior_position * SAMPLE_BYTES + STACK_BYTES
            actions.append(
                int.from_bytes(self._mapping[action_offset : action_offset + 4], "little")
            )
        return torch.tensor(actions, dtype=torch.int32)

    def close(self) -> None:
        self._mapping.close()
        self._file.close()


def _split_episodes(count: int, fraction: float, seed: int) -> tuple[list[int], list[int]]:
    if count < 2:
        raise ValueError("teacher dataset needs at least two episodes")
    indices = list(range(count))
    random.Random(seed).shuffle(indices)
    validation_count = min(count - 1, max(1, round(count * fraction)))
    return indices[validation_count:], indices[:validation_count]
