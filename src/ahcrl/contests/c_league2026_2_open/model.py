"""小型のModula対応Actor-Criticモデル。"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from ahcrl.nn.fusion_blocks import SequenceStack, UnitGELU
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
LINE_ACTION_COUNT = 4 * BOARD_SIZE
TERMINATE_ACTION_TYPE = 4
LINE_SEQUENCE_BLOCKS = 1


class _BoardEncoder(nn.Module):
    """Embed binary board fields and absolute coordinates with a ConvNeXt trunk."""

    def __init__(self, channels: int, blocks: int) -> None:
        super().__init__()
        self.target_embedding = ModularEmbedding(2, BOARD_EMBEDDING_DIM)
        self.occupied_embedding = ModularEmbedding(2, BOARD_EMBEDDING_DIM)
        self.trunk = make_trunk(
            in_channels=BOARD_EMBEDDING_DIM * 2 + 2,
            channels=channels,
            blocks=blocks,
        )
        coordinate = torch.linspace(-1.0, 1.0, BOARD_SIZE)
        row, column = torch.meshgrid(coordinate, coordinate, indexing="ij")
        self.register_buffer("board_coordinates", torch.stack((row, column)).unsqueeze(0))

    def forward(self, target: torch.Tensor, occupied: torch.Tensor) -> torch.Tensor:
        target_features = self.target_embedding(target.long()).permute(0, 3, 1, 2)
        occupied_features = self.occupied_embedding(occupied.long()).permute(0, 3, 1, 2)
        board_coordinates = cast(torch.Tensor, self.board_coordinates)
        coordinates = board_coordinates.to(dtype=target_features.dtype).expand(
            target_features.shape[0], -1, -1, -1
        )
        return self.trunk(torch.cat((target_features, occupied_features, coordinates), dim=1))

    def modula_node(self, prefix: str = "") -> ModulaGraphNode:
        """Declare the existing sequential allocation policy explicitly."""
        return ModulaGraphNode(
            "sequence",
            tuple(
                module_to_modula_graph(getattr(self, name), f"{prefix}.{name}" if prefix else name)
                for name in ("target_embedding", "occupied_embedding", "trunk")
            ),
        )


class PolicyNetwork(nn.Module):
    def __init__(self, channels: int, blocks: int) -> None:
        super().__init__()
        if blocks < 1:
            raise ValueError("model_blocks must be positive")
        self.encoder = _BoardEncoder(channels, blocks)
        self.line_position_embedding = ModularEmbedding(BOARD_SIZE, channels)
        self.line_encoder = SequenceStack(channels, LINE_SEQUENCE_BLOCKS)
        self.action_type_embedding = ModularEmbedding(
            TERMINATE_ACTION_TYPE + 1, ACTION_EMBEDDING_DIM
        )
        self.head = ModularSequential(
            ModularLinear(channels * 3 + ACTION_EMBEDDING_DIM, channels * 2),
            UnitGELU(),
            ModularReadoutLinear(channels * 2, 1, bias=False),
        )
        self.register_buffer("line_positions", torch.arange(BOARD_SIZE, dtype=torch.long))
        self.register_buffer(
            "action_types",
            torch.cat(
                (
                    torch.arange(4, dtype=torch.long).repeat_interleave(BOARD_SIZE),
                    torch.tensor((TERMINATE_ACTION_TYPE,), dtype=torch.long),
                )
            ),
        )

    @staticmethod
    def _extract_action_lines(features: torch.Tensor) -> torch.Tensor:
        """Return all regular actions' lines in their entrance-to-depth order.

        The result is ordered by the Rust environment's action mapping:
        left rows, right rows, top columns, and bottom columns.
        """
        left = features.permute(0, 2, 3, 1)
        right = left.flip(dims=(2,))
        top = features.permute(0, 3, 2, 1)
        bottom = top.flip(dims=(2,))
        return torch.cat((left, right, top, bottom), dim=1)

    def forward(self, target: torch.Tensor, occupied: torch.Tensor) -> torch.Tensor:
        spatial_features = self.encoder(target, occupied)
        global_features = spatial_features.mean(dim=(-2, -1))
        lines = self._extract_action_lines(spatial_features)
        line_positions = cast(torch.Tensor, self.line_positions)
        lines = lines + self.line_position_embedding(line_positions)[None, None]
        encoded_lines = self.line_encoder(
            lines.flatten(0, 1),
            torch.ones(
                lines.shape[0] * LINE_ACTION_COUNT,
                BOARD_SIZE,
                dtype=torch.bool,
                device=lines.device,
            ),
        )
        line_features = torch.cat(
            (encoded_lines.mean(dim=1), encoded_lines.amax(dim=1)), dim=-1
        ).unflatten(0, (global_features.shape[0], LINE_ACTION_COUNT))
        termination_line_features = global_features.new_zeros(
            global_features.shape[0], 1, global_features.shape[1] * 2
        )
        action_line_features = torch.cat((line_features, termination_line_features), dim=1)
        action_types = cast(torch.Tensor, self.action_types)
        inputs = torch.cat(
            (
                global_features[:, None, :].expand(-1, ACTION_COUNT, -1),
                action_line_features,
                self.action_type_embedding(action_types)[None].expand(
                    global_features.shape[0], -1, -1
                ),
            ),
            dim=-1,
        )
        return self.head(inputs).squeeze(-1)

    def modula_node(self, prefix: str = "") -> ModulaGraphNode:
        """Declare the existing sequential allocation policy explicitly."""
        return ModulaGraphNode(
            "sequence",
            tuple(
                module_to_modula_graph(getattr(self, name), f"{prefix}.{name}" if prefix else name)
                for name in (
                    "encoder",
                    "line_position_embedding",
                    "line_encoder",
                    "action_type_embedding",
                    "head",
                )
            ),
        )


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

    def modula_node(self, prefix: str = "") -> ModulaGraphNode:
        """Declare the existing sequential allocation policy explicitly."""
        return ModulaGraphNode(
            "sequence",
            tuple(
                module_to_modula_graph(getattr(self, name), f"{prefix}.{name}" if prefix else name)
                for name in ("encoder", "head")
            ),
        )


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
