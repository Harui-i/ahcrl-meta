"""Canonical staircase observations: order U8[B,8,9], target U8[B,8].

Window assignment and color flips are absorbed into the canonical target by
Rust. Paper k covers bits 0..k; bit k is zero and earlier bits are one.
Actions are paper*9 + insertion depth; 81 stops the active group.
The environment advances groups in order 0..7; the policy never selects a group.
"""

from __future__ import annotations

import torch

N = 64
K = 192
GROUPS = 8
BITS = 8
PAPERS = 9
GROUP_ACTIONS = PAPERS * PAPERS
FINISH_ACTION = GROUP_ACTIONS
ACTION_COUNT = FINISH_ACTION + 1
OBSERVATION_NAMES = ("order", "target", "global", "group")
ADJACENCY_FEATURES = 256 * (PAPERS + 1) ** 2
TARGET_FEATURE_OFFSET = ADJACENCY_FEATURES
VISIBLE_FEATURE_OFFSET = TARGET_FEATURE_OFFSET + 256
FEATURE_COUNT = VISIBLE_FEATURE_OFFSET + BITS * 2 * PAPERS * 2
ACTIVE_FEATURES = PAPERS + 1 + 1 + BITS
TARGET_FEATURE_INDEX = PAPERS + 1
VISIBLE_FEATURE_INDEX = TARGET_FEATURE_INDEX + 1


def encode_observation(
    order: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Target-conditioned adjacency/ownership features and exact legal mask."""
    order = order.long()
    target = target.long()
    boundary = torch.full_like(order[..., :1], PAPERS)
    left = torch.cat((boundary, order), -1)
    right = torch.cat((order, boundary), -1)
    edges = (target[..., None] * (PAPERS + 1) + left) * (PAPERS + 1) + right
    target_ids = TARGET_FEATURE_OFFSET + target[..., None]

    window = torch.arange(BITS, device=order.device)
    covers = order[..., None] >= window
    exposed = covers & (covers.long().cumsum(-2) == 1)
    visible_by_rank = exposed.any(-1)
    visible = torch.zeros_like(visible_by_rank).scatter(-1, order, visible_by_rank)
    ranks = order.argsort(-1)
    depth = torch.arange(PAPERS, device=order.device)
    legal = visible[..., None] & (ranks[..., None] != depth)
    owner_rank = covers.long().argmax(-2)
    owner = order.gather(-1, owner_rank)
    wanted = (target[..., None] >> window) & 1
    shown = (owner > window).long()
    visible_ids = VISIBLE_FEATURE_OFFSET + ((window * 2 + wanted) * PAPERS + owner) * 2 + shown
    return torch.cat((edges, target_ids, visible_ids), -1), legal.flatten(-2)


def encode_active_observation(
    order: torch.Tensor, target: torch.Tensor, group: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The same local NN handles every group, without group-ID features."""
    rows = torch.arange(order.shape[0], device=order.device)
    active = group.squeeze(-1).long()
    return encode_observation(order[rows, active].unsqueeze(1), target[rows, active].unsqueeze(1))
