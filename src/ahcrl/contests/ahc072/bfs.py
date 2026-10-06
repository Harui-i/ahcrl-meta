"""Static floor-path distances, shared by BC and PPO with a board-level cache."""

from collections import deque
from functools import lru_cache

import numpy as np
import torch

from .encoder import MAX_BOARD_SIZE, MAX_COLORS

UNREACHABLE = MAX_BOARD_SIZE**2


@lru_cache(maxsize=32768)
def _board_distances(floor: bytes, nests: bytes, height: int, width: int) -> np.ndarray:
    area = height * width
    neighbors: list[list[int]] = [[] for _ in range(area)]
    for cell in range(area):
        if not floor[cell]:
            continue
        row, col = divmod(cell, width)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            r, c = row + dr, col + dc
            if 0 <= r < height and 0 <= c < width and floor[r * width + c]:
                neighbors[cell].append(r * width + c)
    result = np.full((MAX_COLORS, area), UNREACHABLE, dtype=np.int16)
    for goal, color in enumerate(nests):
        if not 1 <= color <= MAX_COLORS or not floor[goal]:
            continue
        distances = [UNREACHABLE] * area
        distances[goal] = 0
        queue = deque([goal])
        while queue:
            cell = queue.popleft()
            for neighbor in neighbors[cell]:
                if distances[neighbor] == UNREACHABLE:
                    distances[neighbor] = distances[cell] + 1
                    queue.append(neighbor)
        result[color - 1] = distances
    return result.reshape(MAX_COLORS, height, width)


@torch.library.custom_op(
    "ahcrl::ahc072_bfs_distances", mutates_args=(), tags=(torch.Tag.cudagraph_unsafe,)
)
def bfs_distances(floor: torch.Tensor, nests: torch.Tensor) -> torch.Tensor:
    """Return integer distances; 400 marks walls, absent nests, and unreachable cells.

    BFS depends only on fixed terrain and nests, not the changing slime stacks.
    The custom operator lets compiled forwards reuse the same CPU board cache.
    Host transfers and NumPy execution must stay outside CUDA graph capture.
    """
    floors = floor.detach().to(device="cpu", dtype=torch.uint8).numpy()
    nest_boards = nests.detach().to(device="cpu", dtype=torch.uint8).numpy()
    height, width = floors.shape[-2:]
    result = np.stack(
        [
            _board_distances(f.tobytes(), n.tobytes(), height, width)
            for f, n in zip(floors, nest_boards, strict=True)
        ]
    )
    return torch.from_numpy(result).to(floor.device)


@bfs_distances.register_fake
def _fake_bfs_distances(floor: torch.Tensor, nests: torch.Tensor) -> torch.Tensor:
    del nests
    return torch.empty(
        floor.shape[0], MAX_COLORS, *floor.shape[-2:], device=floor.device, dtype=torch.int16
    )


def distance_features(distances: torch.Tensor) -> torch.Tensor:
    """Encode path length / 20 and reachability separately, without fake long paths."""
    reachable = distances.lt(UNREACHABLE)
    length = torch.where(reachable, distances, 0).float() / MAX_BOARD_SIZE
    return torch.stack((length, reachable.float()), dim=-1)
