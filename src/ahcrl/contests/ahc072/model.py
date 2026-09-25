"""Cell-wise, embedding-based actor-critic model for AHC072."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from ahcrl.nn.fusion_blocks import SequenceStack, SpatialStack, UnitGELU
from ahcrl.nn.modula import (
    ModulaGraphNode,
    ModularEmbedding,
    ModularLinear,
    ModularReadoutLinear,
    ModularSequential,
    module_to_modula_graph,
    validate_modula_graph,
)

from .encoder import (
    ACTION_COUNT,
    ACTIONS_PER_SOURCE,
    MAX_BOARD_SIZE,
    MAX_COLORS,
    MAX_STACK_HEIGHT,
)

BOARD_AREA = MAX_BOARD_SIZE * MAX_BOARD_SIZE
DIRECTION_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _action_parameter_layout() -> tuple[torch.Tensor, ...]:
    retained: list[int] = []
    directions: list[int] = []
    lengths: list[int] = []
    for keep in range(MAX_STACK_HEIGHT):
        for direction in range(4):
            for length in range(1, keep + 2):
                retained.append(keep)
                directions.append(direction)
                lengths.append(length)
    return tuple(
        torch.tensor(values, dtype=torch.long) for values in (retained, directions, lengths)
    )


class _BoardEncoder(nn.Module):
    """Turn typed board fields into contextual per-cell features."""

    def __init__(self, channels: int, blocks: int) -> None:
        super().__init__()
        self.floor_embedding = ModularEmbedding(2, 8)
        self.nest_embedding = ModularEmbedding(MAX_COLORS + 1, 16)
        self.slime_embedding = ModularEmbedding(MAX_COLORS + 1, 16)
        self.level_embedding = ModularEmbedding(MAX_STACK_HEIGHT, 16)
        self.stack_sequence = SequenceStack(16, blocks=2)
        self.cell_encoder = ModularSequential(
            ModularLinear(8 + 16 + 16 + 16 + 16 + 3 + 2, channels * 4),
            UnitGELU(),
            ModularLinear(channels * 4, channels),
        )
        self.global_encoder = ModularSequential(
            ModularLinear(MAX_COLORS + 1, channels * 2),
            UnitGELU(),
            ModularLinear(channels * 2, channels),
        )
        self.spatial = SpatialStack(channels, blocks)
        coord = torch.linspace(-1.0, 1.0, MAX_BOARD_SIZE)
        row, col = torch.meshgrid(coord, coord, indexing="ij")
        self.register_buffer(
            "coordinates", torch.stack((row, col), dim=-1).reshape(1, BOARD_AREA, 2)
        )
        self.register_buffer("levels", torch.arange(MAX_STACK_HEIGHT, dtype=torch.long))

    @staticmethod
    def _infer_height(stacks: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        batch = stacks.shape[0]
        # Stack colors use zero for empty and color + 1 for occupied slots.
        # The action mask remains a consistency fallback for observations that
        # contain a stack whose top color is zero in older cached rollouts.
        legal = action_mask.reshape(batch, BOARD_AREA, ACTIONS_PER_SOURCE).bool()
        keep, _, _ = (value.to(device=stacks.device) for value in _action_parameter_layout())
        legal_heights = (legal.to(torch.long) * (keep + 1).view(1, 1, -1)).amax(dim=-1)
        nonzero = stacks.reshape(batch, MAX_STACK_HEIGHT, BOARD_AREA).ne(0)
        level_numbers = torch.arange(1, MAX_STACK_HEIGHT + 1, device=stacks.device).view(1, -1, 1)
        observed_heights = (nonzero.to(torch.long) * level_numbers).amax(dim=1)
        return torch.maximum(legal_heights, observed_heights).clamp_(0, MAX_STACK_HEIGHT)

    def forward(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = floor.shape[0]
        device = floor.device
        floor_flat = floor.long().reshape(batch, BOARD_AREA)
        nests_flat = nests.long().reshape(batch, BOARD_AREA)
        stacks_flat = stacks.long().reshape(batch, MAX_STACK_HEIGHT, BOARD_AREA)
        heights = self._infer_height(stacks, action_mask)
        level_ids = cast(torch.Tensor, self.levels).view(1, MAX_STACK_HEIGHT, 1)
        occupied = level_ids < heights[:, None, :]
        colors = stacks_flat.clamp(0, MAX_COLORS)
        level_features = self.slime_embedding(colors)
        level_features = level_features + self.level_embedding(level_ids)
        sequence_input = level_features.permute(0, 2, 1, 3).reshape(
            batch * BOARD_AREA, MAX_STACK_HEIGHT, 16
        )
        sequence_mask = occupied.permute(0, 2, 1).reshape(batch * BOARD_AREA, MAX_STACK_HEIGHT)
        sequence_features = self.stack_sequence(sequence_input, sequence_mask)
        sequence_masked = sequence_features * sequence_mask.unsqueeze(-1).to(
            sequence_features.dtype
        )
        stack_mean = sequence_masked.sum(dim=1) / sequence_mask.sum(dim=1, keepdim=True).clamp_min(
            1
        )
        stack_max = sequence_features.masked_fill(
            ~sequence_mask.unsqueeze(-1), torch.finfo(sequence_features.dtype).min
        ).amax(dim=1)
        stack_max = torch.where(sequence_mask.any(dim=1, keepdim=True), stack_max, 0.0)
        stack_features = torch.cat((stack_mean, stack_max), dim=-1).reshape(batch, BOARD_AREA, 32)

        top_index = (heights - 1).clamp_min(0).unsqueeze(1)
        top_color = stacks_flat.gather(1, top_index).squeeze(1)
        top_embedding = self.slime_embedding(top_color.clamp(0, MAX_COLORS))
        top_embedding = top_embedding * heights.gt(0).unsqueeze(-1).to(top_embedding.dtype)

        coords = (
            cast(torch.Tensor, self.coordinates).to(dtype=stack_mean.dtype).expand(batch, -1, -1)
        )
        cell_numeric = torch.stack(
            (
                floor_flat.to(stack_mean.dtype),
                (heights.to(stack_mean.dtype) / MAX_STACK_HEIGHT),
                heights.gt(0).to(stack_mean.dtype),
            ),
            dim=-1,
        )
        cell_input = torch.cat(
            (
                self.floor_embedding(floor_flat),
                self.nest_embedding(nests_flat.clamp(0, MAX_COLORS)),
                stack_features,
                top_embedding,
                cell_numeric,
                coords,
            ),
            dim=-1,
        )
        # Add per-color remaining counts as a compact, order-aware global signal.
        color_ids = torch.arange(1, MAX_COLORS + 1, device=device).view(1, MAX_COLORS, 1)
        remaining = (
            ((stacks_flat[:, None, :, :] == color_ids[:, :, None, :]) & occupied[:, None, :, :])
            .sum(dim=(-1, -2))
            .to(cell_input.dtype)
        )
        remaining = remaining / max(1, BOARD_AREA)
        remaining_count = heights.sum(dim=1, keepdim=True).to(cell_input.dtype) / BOARD_AREA
        global_features = self.global_encoder(torch.cat((remaining, remaining_count), dim=-1))
        cells = self.cell_encoder(cell_input) + global_features[:, None, :]
        spatial = cells.transpose(1, 2).reshape(batch, -1, MAX_BOARD_SIZE, MAX_BOARD_SIZE)
        valid = floor.reshape(batch, MAX_BOARD_SIZE, MAX_BOARD_SIZE).to(spatial.dtype)
        return (
            self.spatial(spatial, valid),
            heights.reshape(batch, MAX_BOARD_SIZE, MAX_BOARD_SIZE),
            valid,
        )


class _ActionHead(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.retained_embedding = ModularEmbedding(MAX_STACK_HEIGHT, 8)
        self.direction_embedding = ModularEmbedding(4, 8)
        self.length_embedding = ModularEmbedding(MAX_STACK_HEIGHT, 8)
        self.moved_embedding = ModularEmbedding(MAX_STACK_HEIGHT + 1, 8)
        self.source_branch = ModularLinear(channels, channels)
        self.destination_branch = ModularLinear(channels, channels)
        self.pool_branch = ModularLinear(channels * 2, channels)
        self.parameter_branch = ModularLinear(32 + 5 + 1, channels)
        self.fusion = ModularSequential(
            UnitGELU(),
            ModularLinear(channels, channels),
            UnitGELU(),
            ModularReadoutLinear(channels, 1, bias=False),
        )
        keep, direction, length = _action_parameter_layout()
        self.register_buffer("retained", keep)
        self.register_buffer("direction", direction)
        self.register_buffer("length", length)
        rows = torch.arange(MAX_BOARD_SIZE).repeat_interleave(MAX_BOARD_SIZE)
        cols = torch.arange(MAX_BOARD_SIZE).repeat(MAX_BOARD_SIZE)
        self.register_buffer("source_rows", rows)
        self.register_buffer("source_cols", cols)

    def forward(
        self,
        spatial: torch.Tensor,
        heights: torch.Tensor,
        action_mask: torch.Tensor,
        floor: torch.Tensor,
        source_ids: torch.Tensor,
    ) -> torch.Tensor:
        batch, channels, _, _ = spatial.shape
        cells = spatial.flatten(2).transpose(1, 2)
        cell_heights = heights.reshape(batch, BOARD_AREA)
        valid = floor.reshape(batch, BOARD_AREA).to(spatial.dtype)
        denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = (cells * valid.unsqueeze(-1)).sum(dim=1) / denom
        maximum = cells.masked_fill(valid.unsqueeze(-1) <= 0, torch.finfo(spatial.dtype).min).amax(
            dim=1
        )
        pooled = torch.cat((mean, maximum), dim=-1)

        directions = cast(torch.Tensor, self.direction)
        lengths = cast(torch.Tensor, self.length)
        retained = cast(torch.Tensor, self.retained)
        source_rows = cast(torch.Tensor, self.source_rows)
        source_cols = cast(torch.Tensor, self.source_cols)
        dr = torch.tensor(DIRECTION_DELTAS, device=spatial.device)[directions]
        delta_row = dr[:, 0] * lengths
        delta_col = dr[:, 1] * lengths
        dest_row = source_rows[source_ids, None] + delta_row[None, :]
        dest_col = source_cols[source_ids, None] + delta_col[None, :]
        in_bounds = (
            (dest_row >= 0)
            & (dest_row < MAX_BOARD_SIZE)
            & (dest_col >= 0)
            & (dest_col < MAX_BOARD_SIZE)
        )
        destination_ids = dest_row.clamp(0, MAX_BOARD_SIZE - 1) * MAX_BOARD_SIZE + dest_col.clamp(
            0, MAX_BOARD_SIZE - 1
        )
        destination = cells.gather(1, destination_ids.unsqueeze(-1).expand(-1, -1, channels))
        source = cells.gather(1, source_ids[:, None, None].expand(-1, 1, channels)).expand(
            -1, ACTIONS_PER_SOURCE, -1
        )
        source_height = cell_heights.gather(1, source_ids[:, None]).expand(-1, ACTIONS_PER_SOURCE)
        destination_height = cell_heights.gather(1, destination_ids)
        keep = retained.view(1, -1).expand(batch, -1)
        moved = (source_height - keep).clamp(0, MAX_STACK_HEIGHT)
        parameter = torch.cat(
            (
                self.retained_embedding(retained)
                .view(1, ACTIONS_PER_SOURCE, 8)
                .expand(batch, -1, -1),
                self.direction_embedding(directions)
                .view(1, ACTIONS_PER_SOURCE, 8)
                .expand(batch, -1, -1),
                self.length_embedding(lengths - 1)
                .view(1, ACTIONS_PER_SOURCE, 8)
                .expand(batch, -1, -1),
                self.moved_embedding(moved),
                (
                    torch.stack(
                        (
                            keep.to(spatial.dtype) / MAX_STACK_HEIGHT,
                            moved.to(spatial.dtype) / MAX_STACK_HEIGHT,
                            source_height.to(spatial.dtype) / MAX_STACK_HEIGHT,
                            destination_height.to(spatial.dtype) / MAX_STACK_HEIGHT,
                            lengths.view(1, -1).expand(batch, -1).to(spatial.dtype)
                            / MAX_STACK_HEIGHT,
                        ),
                        dim=-1,
                    )
                ),
                action_mask.reshape(batch, BOARD_AREA, ACTIONS_PER_SOURCE)
                .gather(1, source_ids[:, None, None].expand(-1, 1, ACTIONS_PER_SOURCE))
                .squeeze(1)
                .unsqueeze(-1)
                .to(spatial.dtype),
            ),
            dim=-1,
        )
        pooled_features = self.pool_branch(pooled)[:, None, :]
        fused = (
            self.source_branch(source)
            + self.destination_branch(destination * in_bounds[:, :, None])
            + pooled_features
            + self.parameter_branch(parameter)
        ) / 4.0
        return self.fusion(fused).squeeze(-1)


class _Actor(nn.Module):
    def __init__(self, channels: int, spatial_blocks: int) -> None:
        super().__init__()
        self.encoder = _BoardEncoder(channels, spatial_blocks)
        self.source_head = ModularSequential(
            ModularLinear(channels * 2, channels),
            UnitGELU(),
            ModularReadoutLinear(channels, 1, bias=False),
        )
        self.head = _ActionHead(channels)

    def source_logits(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        spatial, _, valid = self.encoder(floor, nests, stacks, action_mask)
        return self._source_logits(spatial, valid)

    def _source_logits(self, spatial: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        cells = spatial.flatten(2).transpose(1, 2)
        cell_valid = valid.flatten(1)
        mean = (cells * cell_valid.unsqueeze(-1)).sum(1) / cell_valid.sum(
            1, keepdim=True
        ).clamp_min(1)
        source_input = torch.cat((cells, mean[:, None, :].expand_as(cells)), dim=-1)
        return self.source_head(source_input).squeeze(-1)

    def forward(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
        source_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        spatial, heights, valid = self.encoder(floor, nests, stacks, action_mask)
        return self._source_logits(spatial, valid), self.head(
            spatial, heights, action_mask, floor, source_ids
        )


class _Critic(nn.Module):
    def __init__(self, channels: int, spatial_blocks: int) -> None:
        super().__init__()
        self.encoder = _BoardEncoder(channels, spatial_blocks)
        self.head = ModularSequential(
            ModularLinear(channels * 2 + 1, channels * 2),
            UnitGELU(),
            ModularLinear(channels * 2, channels),
            UnitGELU(),
            ModularReadoutLinear(channels, 1, bias=False),
        )

    def forward(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        spatial, heights, valid = self.encoder(floor, nests, stacks, action_mask)
        flat = spatial.flatten(2)
        valid_flat = valid.flatten(1)
        average = (flat * valid_flat[:, None]).sum(-1) / valid_flat.sum(-1, keepdim=True).clamp_min(
            1
        )
        maximum = flat.masked_fill(valid_flat[:, None] <= 0, torch.finfo(flat.dtype).min).amax(-1)
        global_counts = heights.sum(dim=(1, 2), keepdim=False).to(spatial.dtype).unsqueeze(-1)
        global_counts = global_counts / BOARD_AREA
        return self.head(torch.cat((average, maximum, global_counts), dim=-1)).squeeze(-1)


class PPOModel(nn.Module):
    """Independent actor and critic over AHC072's structured observations."""

    ACTION_COUNT = ACTION_COUNT

    def __init__(
        self,
        *,
        architecture: str = "cell_stack_sequence_v3_autoregressive",
        channels: int = 64,
        spatial_blocks: int = 4,
        blocks: int | None = None,
    ) -> None:
        super().__init__()
        if architecture != "cell_stack_sequence_v3_autoregressive":
            raise ValueError(f"unsupported AHC072 architecture: {architecture}")
        if blocks is not None:
            spatial_blocks = blocks
        self.architecture = architecture
        self.policy = _Actor(channels, spatial_blocks)
        self.value = _Critic(channels, spatial_blocks)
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
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
        source_ids: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        inputs = (floor, nests, stacks, action_mask)
        return self.policy(*inputs, source_ids), self.value(*inputs)

    def source_logits(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.policy.source_logits(floor, nests, stacks, action_mask)

    def policy_logits(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
        source_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.policy(floor, nests, stacks, action_mask, source_ids)

    def value_predictions(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.value(floor, nests, stacks, action_mask)


__all__ = ["PPOModel"]
