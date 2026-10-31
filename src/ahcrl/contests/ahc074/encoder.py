"""Compact fixed-paper NNUE observations and local action coordinates.

papers/order: U8[B,16,12], target: U8[B,16] (four-bit values), global: F32[B,4].
Each group contains four block papers and eight single-window papers.
Actions are group*144 + paper*12 + local insertion depth; 2304 is Finish.
"""

from __future__ import annotations

import numpy as np
import torch

N = 64
K = 192
GROUPS = 16
PAPERS = 12
GROUP_ACTIONS = PAPERS * PAPERS
FINISH_ACTION = GROUPS * GROUP_ACTIONS
ACTION_COUNT = FINISH_ACTION + 1
OBSERVATION_NAMES = ("papers", "order", "target", "global")
ADJACENCY_FEATURES = 16 * 13 * 13
NODE_FEATURES = 16 * PAPERS * 25
GROUP_FEATURE_OFFSET = ADJACENCY_FEATURES + NODE_FEATURES + 16
VISIBLE_FEATURE_OFFSET = GROUP_FEATURE_OFFSET + GROUPS
FEATURE_COUNT = VISIBLE_FEATURE_OFFSET + 4 * 2 * PAPERS * 2
ACTIVE_FEATURES = 13 + PAPERS + 1 + 1 + 4
PAPER_IDS = np.array(
    [[4 * g + k for k in range(4)] + [64 + 8 * g + k for k in range(8)] for g in range(GROUPS)]
)


def encode_observation(
    papers: torch.Tensor, order: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """31 active feature IDs and exact legal-action mask per group.

    Adjacency uses local IDs; node features bind those IDs to their actual
    patterns. Thus identical patterns with different paper IDs remain distinct.
    """
    order = order.long()
    target = target.long()
    boundary = torch.full_like(order[..., :1], PAPERS)
    left = torch.cat((boundary, order), -1)
    right = torch.cat((order, boundary), -1)
    edges = (target[..., None] * 13 + left) * 13 + right
    local = torch.arange(PAPERS, device=papers.device)
    nodes = ADJACENCY_FEATURES + (target[..., None] * PAPERS + local) * 25 + papers.long()
    target_ids = ADJACENCY_FEATURES + NODE_FEATURES + target[..., None]

    codes = papers.gather(-1, order).long()
    single = 1 << ((codes - 16).clamp(0, 7) // 2)
    opaque = torch.where(codes < 16, 15, torch.where(codes < 24, single, 0))
    bits = 1 << torch.arange(4, device=papers.device)
    covers = (opaque[..., None] & bits) != 0
    exposed = covers & (covers.long().cumsum(-2) == 1)
    visible_by_rank = exposed.any(-1)
    visible = torch.zeros_like(visible_by_rank).scatter(-1, order, visible_by_rank)
    ranks = order.argsort(-1)
    depth = torch.arange(PAPERS, device=papers.device)
    # A move back into the same local position changes no window or local state.
    legal = visible[..., None] & (ranks[..., None] != depth)
    group_ids = torch.arange(GROUPS, device=papers.device).view(1, GROUPS, 1).expand_as(target_ids)
    group_ids = GROUP_FEATURE_OFFSET + group_ids
    owner_rank = covers.long().argmax(-2)
    owner = order.gather(-1, owner_rank)
    owner_code = papers.gather(-1, owner).long()
    owner_single = ((owner_code - 16).clamp(0, 7) % 2) << ((owner_code - 16).clamp(0, 7) // 2)
    black = torch.where(owner_code < 16, owner_code, torch.where(owner_code < 24, owner_single, 0))
    window = torch.arange(4, device=papers.device)
    wanted = (target[..., None] >> window) & 1
    shown = (black >> window) & 1
    visible_ids = VISIBLE_FEATURE_OFFSET + ((window * 2 + wanted) * PAPERS + owner) * 2 + shown
    features = torch.cat((edges, nodes, target_ids, group_ids, visible_ids), -1)
    return features, legal.flatten(-2)


def compact_observation(
    plates: np.ndarray, positions: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert the solver-independent teacher storage to compact NNUE inputs."""
    windows = np.arange(GROUPS)[:, None, None] * 4 + np.arange(4)
    local = plates[PAPER_IDS[..., None], windows]
    powers = 1 << np.arange(4)
    opaque = ((local != 0) * powers).sum(-1)
    black = ((local == 2) * powers).sum(-1)
    single = np.maximum(opaque, 1).astype(np.uint8)
    bit = np.array([max(0, int(x).bit_length() - 1) for x in single.ravel()]).reshape(
        GROUPS, PAPERS
    )
    codes = np.where(opaque == 15, black, np.where(opaque == 0, 24, 16 + 2 * bit + (black != 0)))
    order = np.argsort(positions[PAPER_IDS], axis=-1)
    packed_target = (target.reshape(GROUPS, 4) * powers).sum(-1)
    return codes.astype(np.uint8), order.astype(np.uint8), packed_target.astype(np.uint8)


def local_action(raw_action: int, positions: np.ndarray) -> int:
    """Canonical local action equivalent to a raw official paper/depth move."""
    if raw_action == K * K:
        return FINISH_ACTION
    k, d = divmod(raw_action, K)
    group = k // 4 if k < 64 else (k - 64) // 8
    paper = k % 4 if k < 64 else 4 + (k - 64) % 8
    others = PAPER_IDS[group][PAPER_IDS[group] != k]
    ranks = positions[others] - (positions[others] > positions[k])
    depth = int((ranks < d).sum())
    return group * GROUP_ACTIONS + paper * PAPERS + depth
