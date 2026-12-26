"""Contest-specific observation layout (2D Grid ConvNeXt template)."""

from __future__ import annotations

import torch

# TODO: Update these dimensions to match rl-tools/src/lib.rs and eval/main.cpp.
BOARD_CHANNELS = 4
BOARD_HEIGHT = 16
BOARD_WIDTH = 16
GLOBAL_DIM = 4
PER_CELL_ACTIONS = 1
GLOBAL_ACTIONS = 0
ACTION_COUNT = PER_CELL_ACTIONS * BOARD_HEIGHT * BOARD_WIDTH + GLOBAL_ACTIONS
OBS_KEYS: tuple[str, ...] = ("board", "global") if GLOBAL_DIM > 0 else ("board",)
MASK_KEY = "action_mask"


def example_inputs(batch_size: int = 1) -> tuple[torch.Tensor, ...]:
    board = torch.zeros(
        (batch_size, BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH), dtype=torch.float32
    )
    if GLOBAL_DIM > 0:
        global_feat = torch.zeros((batch_size, GLOBAL_DIM), dtype=torch.float32)
        return (board, global_feat)
    return (board,)
