"""小型のModula対応Actor-Criticモデル。"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from ahcrl.nn.fusion_blocks import UnitGELU
from ahcrl.nn.modula import (
    ModulaGraphNode,
    ModularConv2d,
    ModularLinear,
    ModularReadoutLinear,
    ModularSequential,
    module_to_modula_graph,
    validate_modula_graph,
)

from .encoder import ACTION_COUNT, ACTION_FEATURE_COUNT, BOARD_SIZE


def _board_encoder(channels: int) -> ModularSequential:
    return ModularSequential(
        ModularConv2d(2, channels, kernel_size=3, padding=1, bias=False),
        UnitGELU(),
        ModularConv2d(channels, channels, kernel_size=3, padding=1, bias=False),
        UnitGELU(),
    )


class PolicyNetwork(nn.Module):
    def __init__(self, channels: int, blocks: int) -> None:
        super().__init__()
        if blocks < 1:
            raise ValueError("model_blocks must be positive")
        self.encoder = _board_encoder(channels)
        self.head = ModularSequential(
            ModularLinear(channels + ACTION_FEATURE_COUNT, channels * 2),
            UnitGELU(),
            ModularReadoutLinear(channels * 2, 1, bias=False),
        )
        action_ids = torch.arange(ACTION_COUNT, dtype=torch.long)
        terminate = (action_ids == ACTION_COUNT - 1).float()
        direction = (action_ids // BOARD_SIZE).clamp(max=3).float() / 3.0
        line = (action_ids % BOARD_SIZE).float() / (BOARD_SIZE - 1)
        action_features = torch.stack(
            (direction * (1.0 - terminate), line * (1.0 - terminate), terminate), dim=-1
        )
        self.register_buffer("action_features", action_features)

    def forward(self, target: torch.Tensor, occupied: torch.Tensor) -> torch.Tensor:
        board = torch.stack((target.float(), occupied.float()), dim=1)
        features = self.encoder(board).mean(dim=(-2, -1))
        actions = cast(torch.Tensor, self.action_features).to(
            device=features.device, dtype=features.dtype
        )
        inputs = torch.cat(
            (
                features[:, None, :].expand(-1, ACTION_COUNT, -1),
                actions[None, :, :].expand(features.shape[0], -1, -1),
            ),
            dim=-1,
        )
        return self.head(inputs).squeeze(-1)


class ValueNetwork(nn.Module):
    def __init__(self, channels: int, blocks: int) -> None:
        super().__init__()
        if blocks < 1:
            raise ValueError("model_blocks must be positive")
        self.encoder = _board_encoder(channels)
        self.head = ModularSequential(
            ModularLinear(channels, channels * 2),
            UnitGELU(),
            ModularReadoutLinear(channels * 2, 1, bias=False),
        )

    def forward(self, target: torch.Tensor, occupied: torch.Tensor) -> torch.Tensor:
        board = torch.stack((target.float(), occupied.float()), dim=1)
        features = self.encoder(board).mean(dim=(-2, -1))
        return self.head(features).squeeze(-1)


class PPOModel(nn.Module):
    def __init__(self, channels: int = 32, blocks: int = 2) -> None:
        super().__init__()
        self.policy = PolicyNetwork(channels, blocks)
        self.value = ValueNetwork(channels, blocks)
        validate_modula_graph(self.modula_graph())

    def modula_graph(self) -> ModulaGraphNode:
        return ModulaGraphNode(
            "parallel",
            (
                module_to_modula_graph(self.policy, "policy"),
                module_to_modula_graph(self.value, "value"),
            ),
        )

    def forward(
        self, target: torch.Tensor, occupied: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.policy(target, occupied), self.value(target, occupied)

    def policy_logits(self, target: torch.Tensor, occupied: torch.Tensor) -> torch.Tensor:
        return self.policy(target, occupied)

    def value_predictions(self, target: torch.Tensor, occupied: torch.Tensor) -> torch.Tensor:
        return self.value(target, occupied)
