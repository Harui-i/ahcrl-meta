"""小型のModula対応Actor-Criticモデル。"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from ahcrl.nn.fusion_blocks import UnitGELU
from ahcrl.nn.modula import (
    ModulaGraphNode,
    ModularEmbedding,
    ModularLinear,
    ModularReadoutLinear,
    ModularSequential,
    module_to_modula_graph,
    validate_modula_graph,
)
from ahcrl.nn.trunk import make_trunk

from .encoder import ACTION_COUNT, BOARD_SIZE

BOARD_EMBEDDING_DIM = 8
ACTION_EMBEDDING_DIM = 8


class _BoardEncoder(nn.Module):
    """Embed binary board fields before processing them with a ConvNeXt trunk."""

    def __init__(self, channels: int, blocks: int) -> None:
        super().__init__()
        self.target_embedding = ModularEmbedding(2, BOARD_EMBEDDING_DIM)
        self.occupied_embedding = ModularEmbedding(2, BOARD_EMBEDDING_DIM)
        self.trunk = make_trunk(
            in_channels=BOARD_EMBEDDING_DIM * 2,
            channels=channels,
            blocks=blocks,
        )

    def forward(self, target: torch.Tensor, occupied: torch.Tensor) -> torch.Tensor:
        target_features = self.target_embedding(target.long()).permute(0, 3, 1, 2)
        occupied_features = self.occupied_embedding(occupied.long()).permute(0, 3, 1, 2)
        return self.trunk(torch.cat((target_features, occupied_features), dim=1))


class PolicyNetwork(nn.Module):
    def __init__(self, channels: int, blocks: int) -> None:
        super().__init__()
        if blocks < 1:
            raise ValueError("model_blocks must be positive")
        self.encoder = _BoardEncoder(channels, blocks)
        self.direction_embedding = ModularEmbedding(4, ACTION_EMBEDDING_DIM)
        self.terminate_embedding = ModularEmbedding(2, ACTION_EMBEDDING_DIM)
        self.head = ModularSequential(
            ModularLinear(channels + ACTION_EMBEDDING_DIM * 2 + 1, channels * 2),
            UnitGELU(),
            ModularReadoutLinear(channels * 2, 1, bias=False),
        )
        action_ids = torch.arange(ACTION_COUNT, dtype=torch.long)
        self.register_buffer("action_directions", (action_ids // BOARD_SIZE).clamp(max=3))
        self.register_buffer("action_terminates", action_ids == ACTION_COUNT - 1)
        self.register_buffer("action_lines", (action_ids % BOARD_SIZE).float() / (BOARD_SIZE - 1))

    def forward(self, target: torch.Tensor, occupied: torch.Tensor) -> torch.Tensor:
        features = self.encoder(target, occupied).mean(dim=(-2, -1))
        action_directions = cast(torch.Tensor, self.action_directions)
        action_terminates = cast(torch.Tensor, self.action_terminates)
        action_lines = cast(torch.Tensor, self.action_lines)
        directions = self.direction_embedding(action_directions)[None].expand(
            features.shape[0], -1, -1
        )
        terminates = self.terminate_embedding(action_terminates.long())[None].expand(
            features.shape[0], -1, -1
        )
        lines = action_lines.to(device=features.device, dtype=features.dtype)[None, :, None]
        inputs = torch.cat(
            (
                features[:, None, :].expand(-1, ACTION_COUNT, -1),
                directions,
                terminates,
                lines.expand(features.shape[0], -1, -1),
            ),
            dim=-1,
        )
        return self.head(inputs).squeeze(-1)


class ValueNetwork(nn.Module):
    def __init__(self, channels: int, blocks: int) -> None:
        super().__init__()
        if blocks < 1:
            raise ValueError("model_blocks must be positive")
        self.encoder = _BoardEncoder(channels, blocks)
        self.head = ModularSequential(
            ModularLinear(channels, channels * 2),
            UnitGELU(),
            ModularReadoutLinear(channels * 2, 1, bias=False),
        )

    def forward(self, target: torch.Tensor, occupied: torch.Tensor) -> torch.Tensor:
        features = self.encoder(target, occupied).mean(dim=(-2, -1))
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
