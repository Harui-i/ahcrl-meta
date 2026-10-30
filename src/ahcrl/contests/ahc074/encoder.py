"""AHC074 observation layout and exact, parameter-free move features.

plates: U8[B,192,64] (hole=0, white=1, black=2)
positions: I64[B,192], target: U8[B,64], global: F32[B,4].
Action ID is paper*192+insertion_depth; 36864 means finish the order.
"""

from __future__ import annotations

import torch

N = 64
K = 192
FINISH_ACTION = K * K
OBSERVATION_NAMES = ("plates", "positions", "target", "global")
PAPER_FEATURES = 16
MOVE_FEATURES = 16


def visibility(plates: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ranks = torch.where(plates != 0, positions[:, :, None], K)
    first = ranks.argmin(1)
    covered = (plates != 0).any(1)
    colors = plates.gather(1, first[:, None, :]).squeeze(1) == 2
    exposed = (ranks == ranks.amin(1, keepdim=True)) & (plates != 0)
    return exposed, colors & covered


def paper_features(
    plates: torch.Tensor, positions: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    opaque, black = plates != 0, plates == 2
    exposed, display = visibility(plates, positions)
    correct = black == target[:, None, :].bool()
    mismatch = display != target.bool()

    def count(value: torch.Tensor) -> torch.Tensor:
        return value.float().mean(-1)

    # Ratios, rather than IDs, keep features meaningful across generated inputs.
    features = torch.stack(
        (
            count(opaque),
            count(black),
            count(opaque & correct),
            count(opaque & ~correct),
            count(exposed),
            count(exposed & correct),
            count(exposed & ~correct),
            count(opaque & mismatch[:, None]),
            count(opaque & mismatch[:, None] & correct),
            count(opaque & ~mismatch[:, None] & ~correct),
            count(exposed & black),
            count(opaque & ~exposed),
            positions.float() / (K - 1),
            (opaque & correct).sum(-1).float() / opaque.sum(-1).clamp_min(1),
            (exposed & correct).sum(-1).float() / exposed.sum(-1).clamp_min(1),
            count(opaque & target[:, None].bool()),
        ),
        -1,
    )
    return features, exposed.any(-1)


def move_displays(
    plates: torch.Tensor, positions: torch.Tensor, paper: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """All 192 resulting displays and selected-paper exposure, without simulation.

    Remove the selected paper, find each window's front remaining paper, and
    compare its rank to insertion depth. Equality means selected paper is above.
    """
    batch = torch.arange(plates.shape[0], device=plates.device)
    paper = paper.clamp_max(K - 1)  # Finish samples have an unused conditional head.
    selected = plates[batch, paper]
    selected_pos = positions[batch, paper]
    remaining_pos = positions - (positions > selected_pos[:, None]).long()
    other = torch.arange(K, device=plates.device)[None] != paper[:, None]
    ranks = torch.where((plates != 0) & other[:, :, None], remaining_pos[:, :, None], K)
    first_rank, first = ranks.min(1)
    other_black = (plates.gather(1, first[:, None, :]).squeeze(1) == 2) & (first_rank < K)
    depth = torch.arange(K, device=plates.device)[None, :, None]
    new_exposed = (selected[:, None] != 0) & (depth <= first_rank[:, None])
    display = torch.where(new_exposed, selected[:, None] == 2, other_black[:, None])
    old_exposed, _ = visibility(plates, positions)
    return display, new_exposed, old_exposed[batch, paper]


def move_features(
    plates: torch.Tensor, positions: torch.Tensor, target: torch.Tensor, paper: torch.Tensor
) -> torch.Tensor:
    display, exposed, previous_exposed = move_displays(plates, positions, paper)
    _, previous = visibility(plates, positions)
    batch = torch.arange(plates.shape[0], device=plates.device)
    selected_pos = positions[batch, paper.clamp_max(K - 1)]
    target = target[:, None].bool()
    changed = display != previous[:, None]
    before_wrong = previous[:, None] != target
    after_wrong = display != target
    gained = exposed & ~previous_exposed[:, None]
    lost = previous_exposed[:, None] & ~exposed
    depth = torch.arange(K, device=plates.device)[None].expand(plates.shape[0], -1)

    def count(value: torch.Tensor) -> torch.Tensor:
        return value.float().mean(-1)

    return torch.stack(
        (
            depth.float() / (K - 1),
            (depth - selected_pos[:, None]).float() / (K - 1),
            (depth - selected_pos[:, None]).abs().float() / (K - 1),
            count(after_wrong),
            count(before_wrong.expand_as(after_wrong)) - count(after_wrong),
            count(changed),
            count(changed & before_wrong),
            count(changed & ~before_wrong),
            count(exposed),
            count(gained),
            count(lost),
            count(gained & ~after_wrong),
            count(lost & before_wrong),
            count(display),
            (~after_wrong.any(-1)).float(),
            (depth == selected_pos[:, None]).float(),
        ),
        -1,
    )
