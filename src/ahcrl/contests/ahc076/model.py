"""Contest-specific Actor-Critic model (2D Grid ConvNeXt template).

To switch architecture during a contest, swap the base class with
``SetTransformerActorCritic`` or ``MLPActorCritic`` from ``ahcrl.nn``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ahcrl.nn import GridActorCritic

from .encoder import (
    BOARD_CHANNELS,
    BOARD_HEIGHT,
    BOARD_WIDTH,
    GLOBAL_ACTIONS,
    GLOBAL_DIM,
    OBS_KEYS,
    PER_CELL_ACTIONS,
)


class PPOModel(GridActorCritic):
    def __init__(
        self,
        channels: int = 64,
        blocks: int = 4,
        *,
        global_context: bool = False,
        grid_attention: bool = False,
    ) -> None:
        super().__init__(
            board_channels=BOARD_CHANNELS,
            height=BOARD_HEIGHT,
            width=BOARD_WIDTH,
            channels=channels,
            blocks=blocks,
            per_cell_actions=PER_CELL_ACTIONS,
            global_actions=GLOBAL_ACTIONS,
            global_dim=GLOBAL_DIM,
            global_context=global_context,
            grid_attention=grid_attention,
            obs_keys=OBS_KEYS,
        )


def build_model(config: Mapping[str, Any]) -> PPOModel:
    return PPOModel(
        channels=int(config.get("model_channels", 64)),
        blocks=int(config.get("model_blocks", 4)),
        global_context=bool(config.get("model_global_context", False)),
        grid_attention=bool(config.get("model_grid_attention", False)),
    )
