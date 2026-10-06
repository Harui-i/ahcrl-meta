"""Cell-wise, embedding-based actor-critic model for AHC072."""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from ahcrl.nn.fusion_blocks import SequenceStack, SpatialStack, UnitGELU
from ahcrl.nn.modula import ModularEmbedding, ModularLinear, ModularReadoutLinear

from .bfs import bfs_distances, distance_features
from .encoder import (
    ACTION_COUNT,
    ACTIONS_PER_SOURCE,
    COMPACT_ACTION_MASK_SIZE,
    MAX_BOARD_SIZE,
    MAX_COLORS,
    MAX_STACK_HEIGHT,
)

BOARD_AREA = MAX_BOARD_SIZE * MAX_BOARD_SIZE
DIRECTION_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))
CNN_ARCHITECTURE = "cell_stack_sequence_v4_source_conditioned"
TOWER_ATTENTION_ARCHITECTURE = "cell_stack_sequence_v5_tower_attention"
GRID_TOWER_ATTENTION_ARCHITECTURE = "cell_stack_sequence_v6_grid_tower_attention"
SUFFIX_DOT_ARCHITECTURE = "cell_stack_sequence_v7_suffix_dot"
SUFFIX_DOT_FUSION_ARCHITECTURE = "cell_stack_sequence_v8_suffix_dot_local_fusion"
SUFFIX_GOAL_ARCHITECTURE = "cell_stack_sequence_v9_suffix_goal_relative"
SUFFIX_BFS_ARCHITECTURE = "cell_stack_sequence_v10_suffix_goal_bfs"
CANDIDATE_ARCHITECTURES = (
    "cell_stack_sequence_v11_candidate_motion",
    "cell_stack_sequence_v12_candidate_motion_nest",
    "cell_stack_sequence_v13_candidate_motion_distance",
    "cell_stack_sequence_v14_candidate_motion_distance_nest",
    "cell_stack_sequence_v15_candidate_motion_distance_returns",
)
POOLING_MODES = ("mean", "sum", "max", "mean+max", "sum+max")
FEATURE_STAGES = ("tower", "cell", "spatial")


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


def compact_action_mask(mask: torch.Tensor, source_ids: torch.Tensor) -> torch.Tensor:
    """Preserve all mask information consumed for a fixed sampled source.

    Encoder heights also include the old-cache fallback; simply storing stack
    heights would silently change observations with zero-valued top colors.
    """
    legal = mask.reshape(-1, BOARD_AREA, ACTIONS_PER_SOURCE).bool()
    keep = _action_parameter_layout()[0].to(device=mask.device, dtype=torch.uint8)
    legal_heights = (legal.to(torch.uint8) * (keep + 1)).amax(-1)
    selected = legal.gather(1, source_ids[:, None, None].expand(-1, 1, ACTIONS_PER_SOURCE)).squeeze(
        1
    )
    return torch.cat((legal.any(-1).to(torch.uint8), legal_heights, selected.to(torch.uint8)), -1)


class _BoardEncoder(nn.Module):
    """Turn typed board fields into contextual per-cell features."""

    def __init__(
        self,
        channels: int,
        blocks: int,
        board_size: int = MAX_BOARD_SIZE,
        *,
        pooling: str = "mean+max",
        top_passthrough: bool = True,
        bottom_passthrough: bool = False,
        height_input: bool = True,
        occupied_input: bool = True,
        sequence_blocks: int = 2,
        sequence_channels: int = 16,
        goal_relative: bool = False,
        goal_bfs: bool = False,
    ) -> None:
        super().__init__()
        if pooling not in POOLING_MODES:
            raise ValueError(f"unsupported pooling: {pooling}")
        self.board_size = board_size
        self.pooling = pooling
        self.top_passthrough = top_passthrough
        self.bottom_passthrough = bottom_passthrough
        self.height_input = height_input
        self.occupied_input = occupied_input
        self.sequence_channels = sequence_channels
        self.tower_channels = sequence_channels * (
            len(pooling.split("+")) + int(top_passthrough) + int(bottom_passthrough)
        )
        self.floor_embedding = ModularEmbedding(2, 8)
        self.nest_embedding = ModularEmbedding(MAX_COLORS + 1, 16)
        self.slime_embedding = ModularEmbedding(MAX_COLORS + 1, sequence_channels)
        self.level_embedding = ModularEmbedding(MAX_STACK_HEIGHT, sequence_channels)
        self.goal_relative = (
            nn.Sequential(
                ModularLinear(2, sequence_channels, bias=False),
                UnitGELU(),
                ModularLinear(sequence_channels, sequence_channels, bias=False),
            )
            if goal_relative
            else None
        )
        self.goal_distance = (
            nn.Sequential(
                ModularLinear(2, sequence_channels, bias=False),
                UnitGELU(),
                ModularLinear(sequence_channels, sequence_channels, bias=False),
            )
            if goal_bfs
            else None
        )
        self.cell_goal_distance = (
            nn.Sequential(
                ModularLinear(MAX_COLORS * 2, channels, bias=False),
                UnitGELU(),
                ModularLinear(channels, channels, bias=False),
            )
            if goal_bfs
            else None
        )
        self.stack_sequence = SequenceStack(sequence_channels, blocks=sequence_blocks)
        self.cell_encoder = nn.Sequential(
            ModularLinear(
                8 + 16 + self.tower_channels + 3 + int(height_input) + int(occupied_input),
                channels * 4,
            ),
            UnitGELU(),
            ModularLinear(channels * 4, channels),
        )
        self.global_encoder = nn.Sequential(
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

    def encode_sequence(
        self,
        colors: torch.Tensor,
        valid: torch.Tensor,
        goal_deltas: torch.Tensor | None = None,
        goal_distances: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode bottom-to-top color sequences with local, reset level positions."""
        levels = cast(torch.Tensor, self.levels)[None]
        features = self.slime_embedding(colors.long()) + self.level_embedding(levels)
        if self.goal_relative is not None:
            if goal_deltas is None:
                raise ValueError("goal-relative sequences require per-slime goal deltas")
            features = features + self.goal_relative(goal_deltas.float() / MAX_BOARD_SIZE)
        if self.goal_distance is not None:
            if goal_distances is None:
                raise ValueError("BFS sequences require per-slime goal distances")
            features = features + self.goal_distance(distance_features(goal_distances))
        features = self.stack_sequence(features, valid)
        masked = features * valid.unsqueeze(-1).to(features.dtype)
        total = masked.sum(dim=1)
        maximum = features.masked_fill(~valid.unsqueeze(-1), torch.finfo(features.dtype).min).amax(
            dim=1
        )
        maximum = torch.where(valid.any(dim=1, keepdim=True), maximum, 0.0)
        pooled = {
            "mean": total / valid.sum(dim=1, keepdim=True).clamp_min(1),
            "sum": total / MAX_STACK_HEIGHT,
            "max": maximum,
        }
        return torch.cat([pooled[name] for name in self.pooling.split("+")], dim=-1)

    def reversed_suffixes(
        self,
        colors: torch.Tensor,
        heights: torch.Tensor,
        goal_deltas: torch.Tensor | None = None,
        goal_distances: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return one encoded reversed flying group for each retained count k."""
        batch = colors.shape[0]
        levels = cast(torch.Tensor, self.levels)
        indices = heights[:, None] - 1 - levels[None]
        reversed_colors = colors.gather(1, indices.clamp_min(0))
        valid = indices[:, None, :] >= levels[None, :, None]
        sequences = reversed_colors[:, None, :].expand(-1, MAX_STACK_HEIGHT, -1)
        sequences = sequences.masked_fill(~valid, 0)
        suffix_deltas = None
        if goal_deltas is not None:
            reversed_deltas = goal_deltas.gather(
                1, indices.clamp_min(0)[..., None].expand(-1, -1, 2)
            )
            suffix_deltas = reversed_deltas[:, None].expand(-1, MAX_STACK_HEIGHT, -1, -1)
            suffix_deltas = suffix_deltas.reshape(-1, MAX_STACK_HEIGHT, 2)
        suffix_distances = None
        if goal_distances is not None:
            reversed_distances = goal_distances.gather(1, indices.clamp_min(0))
            suffix_distances = reversed_distances[:, None].expand(-1, MAX_STACK_HEIGHT, -1)
            suffix_distances = suffix_distances.reshape(-1, MAX_STACK_HEIGHT)
        encoded = self.encode_sequence(
            sequences.reshape(-1, MAX_STACK_HEIGHT),
            valid.reshape(-1, MAX_STACK_HEIGHT),
            suffix_deltas,
            suffix_distances,
        )
        return encoded.reshape(batch, MAX_STACK_HEIGHT, -1)

    def goal_positions(self, nests: torch.Tensor) -> torch.Tensor:
        """Look up each color's nest coordinates; padding/missing colors use zero."""
        flat = nests.long().reshape(nests.shape[0], -1)
        colors = torch.arange(MAX_COLORS + 1, device=nests.device)
        matches = flat[:, None].eq(colors[None, :, None]) & colors[None, :, None].gt(0)
        ids = matches.to(torch.int8).argmax(-1)
        return torch.stack((ids // self.board_size, ids % self.board_size), -1)

    def sequence_goal_deltas(
        self, positions: torch.Tensor, colors: torch.Tensor, sources: torch.Tensor
    ) -> torch.Tensor:
        goals = positions.gather(1, colors.long()[..., None].expand(-1, -1, 2))
        origins = torch.stack((sources // self.board_size, sources % self.board_size), -1)
        return (goals - origins[:, None]) * colors.gt(0)[..., None]

    def sequence_goal_distances(
        self, distances: torch.Tensor, colors: torch.Tensor, sources: torch.Tensor
    ) -> torch.Tensor:
        per_color = distances.gather(2, sources[:, None, None].expand(-1, MAX_COLORS, 1)).squeeze(
            -1
        )
        return per_color.gather(1, (colors.long() - 1).clamp_min(0))

    @staticmethod
    def _infer_height(stacks: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        batch = stacks.shape[0]
        board_area = stacks.shape[-2] * stacks.shape[-1]
        # Stack colors use zero for empty and color + 1 for occupied slots.
        # The action mask remains a consistency fallback for observations that
        # contain a stack whose top color is zero in older cached rollouts.
        if action_mask.shape[-1] == COMPACT_ACTION_MASK_SIZE:
            legal_heights = (
                action_mask[:, BOARD_AREA : 2 * BOARD_AREA]
                .reshape(batch, MAX_BOARD_SIZE, MAX_BOARD_SIZE)[
                    :, : stacks.shape[-2], : stacks.shape[-1]
                ]
                .flatten(1)
                .long()
            )
        else:
            legal = action_mask.reshape(batch, board_area, ACTIONS_PER_SOURCE).bool()
            keep, _, _ = (value.to(device=stacks.device) for value in _action_parameter_layout())
            legal_heights = (legal.to(torch.long) * (keep + 1).view(1, 1, -1)).amax(dim=-1)
        nonzero = stacks.reshape(batch, MAX_STACK_HEIGHT, board_area).ne(0)
        level_numbers = torch.arange(1, MAX_STACK_HEIGHT + 1, device=stacks.device).view(1, -1, 1)
        observed_heights = (nonzero.to(torch.long) * level_numbers).amax(dim=1)
        return torch.maximum(legal_heights, observed_heights).clamp_(0, MAX_STACK_HEIGHT)

    def forward(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
        goal_bfs_distances: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features, heights, valid = self.forward_features(
            floor,
            nests,
            stacks,
            stage="spatial",
            action_mask=action_mask,
            goal_bfs_distances=goal_bfs_distances,
        )
        return (
            features.transpose(1, 2).reshape(floor.shape[0], -1, self.board_size, self.board_size),
            heights,
            valid,
        )

    def forward_features(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        *,
        stage: str = "spatial",
        action_mask: torch.Tensor | None = None,
        goal_bfs_distances: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read one stage as (batch, cell, channel), without prediction shortcuts."""
        if stage not in FEATURE_STAGES:
            raise ValueError(f"unsupported feature stage: {stage}")
        batch = floor.shape[0]
        device = floor.device
        board_size = self.board_size
        floor = floor[..., :board_size, :board_size]
        nests = nests[..., :board_size, :board_size]
        stacks = stacks[..., :board_size, :board_size]
        floor_area = board_size * board_size
        floor_flat = floor.long().reshape(batch, floor_area)
        nests_flat = nests.long().reshape(batch, floor_area)
        stacks_flat = stacks.long().reshape(batch, MAX_STACK_HEIGHT, floor_area)
        if action_mask is None:
            heights = stacks_flat.ne(0).sum(dim=1)
        else:
            if action_mask.shape[-1] != COMPACT_ACTION_MASK_SIZE:
                action_mask = action_mask.reshape(
                    batch, MAX_BOARD_SIZE, MAX_BOARD_SIZE, ACTIONS_PER_SOURCE
                )[:, :board_size, :board_size].reshape(batch, floor_area, ACTIONS_PER_SOURCE)
            heights = self._infer_height(stacks, action_mask)
        level_ids = cast(torch.Tensor, self.levels).view(1, MAX_STACK_HEIGHT, 1)
        occupied = level_ids < heights[:, None, :]
        colors = stacks_flat.clamp(0, MAX_COLORS)
        sequence_colors = colors.permute(0, 2, 1).reshape(-1, MAX_STACK_HEIGHT)
        sequence_mask = occupied.permute(0, 2, 1).reshape(-1, MAX_STACK_HEIGHT)
        goal_deltas = None
        if self.goal_relative is not None:
            positions = self.goal_positions(nests)
            goals = positions.gather(
                1, colors.permute(0, 2, 1).reshape(batch, -1)[..., None].expand(-1, -1, 2)
            ).reshape(batch, floor_area, MAX_STACK_HEIGHT, 2)
            ids = torch.arange(floor_area, device=device)
            origins = torch.stack((ids // board_size, ids % board_size), -1)
            goal_deltas = (goals - origins[None, :, None]).reshape(-1, MAX_STACK_HEIGHT, 2)
        sequence_distances = None
        if self.goal_distance is not None:
            if goal_bfs_distances is None:
                goal_bfs_distances = bfs_distances(floor, nests)
            assert goal_bfs_distances is not None
            distances = goal_bfs_distances.reshape(batch, MAX_COLORS, floor_area)
            sequence_distances = distances.gather(1, (colors - 1).clamp_min(0))
            sequence_distances = sequence_distances.permute(0, 2, 1).reshape(-1, MAX_STACK_HEIGHT)
        stack_features = self.encode_sequence(
            sequence_colors, sequence_mask, goal_deltas, sequence_distances
        ).reshape(batch, floor_area, -1)
        feature_dtype = stack_features.dtype

        top_index = (heights - 1).clamp_min(0).unsqueeze(1)
        top_color = stacks_flat.gather(1, top_index).squeeze(1)
        top_embedding = self.slime_embedding(top_color.clamp(0, MAX_COLORS))
        top_embedding = top_embedding * heights.gt(0).unsqueeze(-1).to(top_embedding.dtype)
        tower_parts = [stack_features]
        if self.top_passthrough:
            tower_parts.append(top_embedding)
        if self.bottom_passthrough:
            bottom = self.slime_embedding(stacks_flat[:, 0].clamp(0, MAX_COLORS))
            tower_parts.append(bottom * heights.gt(0).unsqueeze(-1).to(bottom.dtype))
        tower = torch.cat(tower_parts, dim=-1)
        heights_grid = heights.reshape(batch, board_size, board_size)
        valid = floor.reshape(batch, board_size, board_size).to(tower.dtype)
        if stage == "tower":
            return tower, heights_grid, valid

        coords = (
            cast(torch.Tensor, self.coordinates)
            .reshape(1, MAX_BOARD_SIZE, MAX_BOARD_SIZE, 2)[:, :board_size, :board_size]
            .reshape(1, floor_area, 2)
        )
        coords = coords.to(dtype=feature_dtype).expand(batch, -1, -1)
        numeric = [floor_flat.to(feature_dtype)]
        if self.height_input:
            numeric.append(heights.to(feature_dtype) / MAX_STACK_HEIGHT)
        if self.occupied_input:
            numeric.append(heights.gt(0).to(feature_dtype))
        cell_numeric = torch.stack(numeric, dim=-1)
        cell_input = torch.cat(
            (
                self.floor_embedding(floor_flat),
                self.nest_embedding(nests_flat.clamp(0, MAX_COLORS)),
                tower,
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
        if self.cell_goal_distance is not None:
            assert goal_bfs_distances is not None
            cell_distances = goal_bfs_distances.reshape(batch, MAX_COLORS, floor_area).transpose(
                1, 2
            )
            cells = cells + self.cell_goal_distance(distance_features(cell_distances).flatten(2))
        if stage == "cell":
            return cells, heights_grid, valid
        spatial = cells.transpose(1, 2).reshape(batch, -1, board_size, board_size)
        return (
            self.spatial(spatial, valid).flatten(2).transpose(1, 2),
            heights_grid,
            valid,
        )

    def retain_feature_stage(self, stage: str) -> None:
        """Remove downstream modules from an experiment encoder after checkpoint loading."""
        if stage not in FEATURE_STAGES:
            raise ValueError(f"unsupported feature stage: {stage}")
        unused = []
        if stage != "spatial":
            unused.append("spatial")
        if stage == "tower":
            unused.extend(
                (
                    "floor_embedding",
                    "nest_embedding",
                    "cell_encoder",
                    "global_encoder",
                    "cell_goal_distance",
                )
            )
        for name in unused:
            delattr(self, name)


class _ActionHead(nn.Module):
    """Score (destination cell, retained height) after conditioning on the source."""

    def __init__(self, channels: int, spatial_blocks: int) -> None:
        super().__init__()
        self.condition_input = nn.Sequential(
            ModularLinear(channels * 2 + 3, channels),
            UnitGELU(),
        )
        self.condition_spatial = SpatialStack(channels, spatial_blocks)
        self.readout = nn.Sequential(
            UnitGELU(),
            ModularReadoutLinear(channels, MAX_STACK_HEIGHT, bias=False),
        )
        keep, direction, length = _action_parameter_layout()
        self.register_buffer("retained", keep)
        rows = torch.arange(MAX_BOARD_SIZE).repeat_interleave(MAX_BOARD_SIZE)
        cols = torch.arange(MAX_BOARD_SIZE).repeat(MAX_BOARD_SIZE)
        self.register_buffer("source_rows", rows)
        self.register_buffer("source_cols", cols)
        dr = torch.tensor(DIRECTION_DELTAS, dtype=torch.long)[direction]
        self.register_buffer("delta_row", dr[:, 0] * length)
        self.register_buffer("delta_col", dr[:, 1] * length)

    def _destination_ids(
        self, source_ids: torch.Tensor, board_size: int = MAX_BOARD_SIZE
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = cast(torch.Tensor, self.source_rows)[source_ids, None]
        cols = cast(torch.Tensor, self.source_cols)[source_ids, None]
        dest_row = rows + cast(torch.Tensor, self.delta_row)[None, :]
        dest_col = cols + cast(torch.Tensor, self.delta_col)[None, :]
        dest_row = dest_row.clamp(0, MAX_BOARD_SIZE - 1)
        dest_col = dest_col.clamp(0, MAX_BOARD_SIZE - 1)
        destination_valid = (dest_row < board_size) & (dest_col < board_size)
        destination_ids = dest_row.clamp_max(board_size - 1) * board_size + dest_col.clamp_max(
            board_size - 1
        )
        return destination_ids, destination_valid

    def forward(
        self,
        spatial: torch.Tensor,
        floor: torch.Tensor,
        source_ids: torch.Tensor,
        board_size: int,
    ) -> torch.Tensor:
        batch, channels, _, _ = spatial.shape
        board_area = board_size * board_size
        cells = spatial.flatten(2).transpose(1, 2)
        source_row = cast(torch.Tensor, self.source_rows)[source_ids]
        source_col = cast(torch.Tensor, self.source_cols)[source_ids]
        source_cells = source_row * board_size + source_col
        source = cells.gather(1, source_cells[:, None, None].expand(-1, 1, channels))
        cell_rows = (
            cast(torch.Tensor, self.source_rows)
            .reshape(MAX_BOARD_SIZE, MAX_BOARD_SIZE)[:board_size, :board_size]
            .reshape(board_area)
        )
        cell_cols = (
            cast(torch.Tensor, self.source_cols)
            .reshape(MAX_BOARD_SIZE, MAX_BOARD_SIZE)[:board_size, :board_size]
            .reshape(board_area)
        )
        row_delta = (cell_rows[None, :] - source_row[:, None]).to(spatial.dtype) / MAX_BOARD_SIZE
        col_delta = (cell_cols[None, :] - source_col[:, None]).to(spatial.dtype) / MAX_BOARD_SIZE
        marker = torch.nn.functional.one_hot(source_cells, board_area).to(spatial.dtype)
        condition = torch.cat(
            (
                cells,
                source.expand(-1, board_area, -1),
                marker.unsqueeze(-1),
                row_delta.unsqueeze(-1),
                col_delta.unsqueeze(-1),
            ),
            dim=-1,
        )
        conditioned = (
            self.condition_input(condition)
            .transpose(1, 2)
            .reshape(batch, channels, board_size, board_size)
        )
        conditioned = self.condition_spatial(conditioned, floor)
        cell_logits = self.readout(conditioned.flatten(2).transpose(1, 2))
        destination_ids, destination_valid = self._destination_ids(source_ids, board_size)
        destination_logits = cell_logits.gather(
            1, destination_ids.unsqueeze(-1).expand(-1, -1, MAX_STACK_HEIGHT)
        )
        destination_logits = torch.where(
            destination_valid.unsqueeze(-1),
            destination_logits,
            torch.zeros_like(destination_logits),
        )
        return destination_logits.gather(
            2,
            cast(torch.Tensor, self.retained).view(1, ACTIONS_PER_SOURCE, 1).expand(batch, -1, -1),
        ).squeeze(-1)


class _Actor(nn.Module):
    def __init__(
        self,
        channels: int,
        spatial_blocks: int,
        board_size: int,
        *,
        context: str = "none",
        attention_blocks: int = 2,
        attention_heads: int = 4,
    ) -> None:
        super().__init__()
        self.board_size = board_size
        self.encoder = (
            _AttentionBoardEncoder(
                channels,
                spatial_blocks,
                board_size,
                attention_blocks=attention_blocks,
                attention_heads=attention_heads,
                attention_scaling="inverse_dim",
            )
            if context == "attention"
            else _BoardEncoder(channels, spatial_blocks, board_size)
        )
        self.source_head = nn.Sequential(
            ModularLinear(channels * 2, channels),
            UnitGELU(),
            ModularReadoutLinear(channels, 1, bias=False),
        )
        self.head = _ActionHead(channels, spatial_blocks)
        self.auxiliary_heads = nn.ModuleDict()

    def source_logits(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        spatial, _, valid = self.encoder(floor, nests, stacks, action_mask)
        return self._source_logits(spatial, valid)

    def actor_context(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        spatial, _, valid = self.encoder(floor, nests, stacks, action_mask)
        source_logits = self._source_logits(spatial, valid)
        return source_logits, spatial, valid

    def policy_logits_from_context(
        self,
        floor: torch.Tensor,
        source_ids: torch.Tensor,
        context: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        source_logits, spatial, _valid = context
        board_size = self.board_size
        return source_logits, self.head(
            spatial, floor[..., :board_size, :board_size], source_ids, board_size
        )

    def _pad_spatial(self, tensor: torch.Tensor) -> torch.Tensor:
        padding = MAX_BOARD_SIZE - self.board_size
        if padding == 0:
            return tensor
        return F.pad(tensor, (0, padding, 0, padding))

    def _source_logits(self, spatial: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        cells = spatial.flatten(2).transpose(1, 2)
        full_cells = self._pad_spatial(spatial).flatten(2).transpose(1, 2)
        full_valid = self._pad_spatial(valid).flatten(1)
        mean = (full_cells * full_valid.unsqueeze(-1)).sum(1) / full_valid.sum(
            1, keepdim=True
        ).clamp_min(1)
        if self.board_size == MAX_BOARD_SIZE:
            source_input = torch.cat((cells, mean[:, None, :].expand_as(cells)), dim=-1)
            return self.source_head(source_input).squeeze(-1)

        source_input = torch.cat((cells, mean[:, None, :].expand_as(cells)), dim=-1)
        active_logits = self.source_head(source_input).squeeze(-1)
        invalid_input = torch.cat((torch.zeros_like(mean[:, None, :]), mean[:, None, :]), dim=-1)
        invalid_logit = self.source_head(invalid_input).squeeze(-1)
        logits = invalid_logit.expand(-1, BOARD_AREA).clone()
        active_ids = (
            cast(torch.Tensor, self.head.source_rows)
            .reshape(MAX_BOARD_SIZE, MAX_BOARD_SIZE)[: self.board_size, : self.board_size]
            .reshape(1, -1)
        )
        logits.scatter_(1, active_ids.expand(spatial.shape[0], -1), active_logits)
        return logits

    def forward(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
        source_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, _ = self.forward_with_features(floor, nests, stacks, action_mask, source_ids)
        return logits

    def forward_with_features(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
        source_ids: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        spatial, _, valid = self.encoder(floor, nests, stacks, action_mask)
        conditional_logits = self.head(
            spatial,
            floor[..., : self.board_size, : self.board_size],
            source_ids,
            self.board_size,
        )
        return (self._source_logits(spatial, valid), conditional_logits), spatial


def _masked_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    valid: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """Run exact masked attention with fixed-capacity packed FlashAttention.

    The unused tail of the KV buffers is outside cu_seq_k[-1]. Keeping that
    capacity fixed lets torch.compile/CUDA graphs handle changing key counts.
    CPU/fp32 callers retain ordinary SDPA.
    """
    if query.device.type != "cuda" or query.dtype not in (torch.float16, torch.bfloat16):
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=valid[:, None, None, :],
            dropout_p=0.0,
            is_causal=False,
            scale=scale,
        )
    from torch.nn.attention.varlen import varlen_attn

    batch, heads, query_length, head_dim = query.shape
    key_length = key.shape[2]
    flat_valid = valid.flatten()
    positions = (flat_valid.to(torch.int32).cumsum(0, dtype=torch.int32) - 1).clamp_min(0)
    indices = positions.long()[:, None, None].expand(-1, heads, head_dim)
    flat_key = key.transpose(1, 2).reshape(-1, heads, head_dim)
    flat_value = value.transpose(1, 2).reshape_as(flat_key)
    packed_key = torch.zeros_like(flat_key).scatter_add(
        0, indices, flat_key * flat_valid[:, None, None]
    )
    packed_value = torch.zeros_like(flat_value).scatter_add(
        0, indices, flat_value * flat_valid[:, None, None]
    )
    cu_seq_q = torch.arange(batch + 1, device=query.device, dtype=torch.int32) * query_length
    lengths = valid.sum(-1, dtype=torch.int32)
    cu_seq_k = torch.cat((lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)))
    attended = cast(
        torch.Tensor,
        varlen_attn(
            query.transpose(1, 2).reshape(-1, heads, head_dim),
            packed_key,
            packed_value,
            cu_seq_q,
            cu_seq_k,
            query_length,
            key_length,
            scale=scale,
        ),
    )
    return attended.reshape(batch, query_length, heads, head_dim).transpose(1, 2)


class _TowerAttention(nn.Module):
    """Modula-aware, noncausal attention over tower, nest, and global tokens."""

    def __init__(self, channels: int, heads: int, scaling: str = "inverse_dim") -> None:
        super().__init__()
        if scaling not in {"inverse_dim", "inverse_sqrt_dim"}:
            raise ValueError("unknown attention scaling")
        if heads < 1 or channels % heads:
            raise ValueError("attention heads must divide channels")
        self.heads = heads
        self.head_dim = channels // heads
        self.logit_scale = self.head_dim ** (-0.5 if scaling == "inverse_sqrt_dim" else -1.0)
        self.query = ModularLinear(channels, channels, bias=False)
        self.key = ModularLinear(channels, channels, bias=False)
        self.value = ModularLinear(channels, channels, bias=False)
        self.output = ModularLinear(channels, channels, bias=False)

    def _split(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = tensor.shape
        return tensor.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        query = self._split(self.query(tokens))
        key = self._split(self.key(tokens))
        value = self._split(self.value(tokens))
        attended = _masked_attention(query, key, value, valid, scale=self.logit_scale)
        merged = attended.transpose(1, 2).reshape_as(tokens)
        return self.output(merged / 3.0) * valid.unsqueeze(-1)


class _TowerAttentionBlock(nn.Module):
    def __init__(
        self, channels: int, heads: int, branch_scale: float, scaling: str = "inverse_dim"
    ) -> None:
        super().__init__()
        self.branch_scale = branch_scale
        self.attention_norm = nn.LayerNorm(channels)
        self.attention = _TowerAttention(channels, heads, scaling)
        self.feedforward_norm = nn.LayerNorm(channels)
        self.feedforward = nn.Sequential(
            ModularLinear(channels, channels * 4, bias=False),
            UnitGELU(),
            ModularLinear(channels * 4, channels, bias=False),
        )

    def forward(self, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        scale = self.branch_scale
        tokens = (1.0 - scale) * tokens + scale * self.attention(self.attention_norm(tokens), valid)
        tokens = tokens * valid.unsqueeze(-1)
        tokens = (1.0 - scale) * tokens + scale * self.feedforward(self.feedforward_norm(tokens))
        return tokens * valid.unsqueeze(-1)


class _TowerAttentionStack(nn.Module):
    def __init__(
        self, channels: int, blocks: int, heads: int, scaling: str = "inverse_dim"
    ) -> None:
        super().__init__()
        if blocks < 1:
            raise ValueError("attention blocks must be positive")
        self.layers = nn.ModuleList(
            _TowerAttentionBlock(channels, heads, 1.0 / (2 * blocks), scaling)
            for _ in range(blocks)
        )

    def forward(self, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            tokens = layer(tokens, valid)
        return tokens


class _AttentionBoardEncoder(_BoardEncoder):
    """Global attention after CNN features; shares Modula-aware PPO attention blocks."""

    def __init__(
        self, *args, attention_blocks: int, attention_heads: int, attention_scaling: str, **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        self.context = _TowerAttentionStack(
            args[0], attention_blocks, attention_heads, attention_scaling
        )

    def forward_features(
        self, floor, nests, stacks, *, stage="spatial", action_mask=None, goal_bfs_distances=None
    ):
        features, heights, valid = super().forward_features(
            floor,
            nests,
            stacks,
            stage=stage,
            action_mask=action_mask,
            goal_bfs_distances=goal_bfs_distances,
        )
        if stage == "spatial":
            features = self.context(features, valid.flatten(1).bool())
        return features, heights, valid


class _TowerActionHead(nn.Module):
    """Score all local actions from source, landing, and matching-nest tokens."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.readout = nn.Sequential(
            ModularLinear(channels * 3 + 10, channels * 2),
            UnitGELU(),
            ModularLinear(channels * 2, channels),
            UnitGELU(),
            ModularReadoutLinear(channels, 1, bias=False),
        )
        retained, direction, length = _action_parameter_layout()
        self.register_buffer("retained", retained)
        self.register_buffer("direction", direction)
        self.register_buffer("length", length)
        rows = torch.arange(MAX_BOARD_SIZE).repeat_interleave(MAX_BOARD_SIZE)
        cols = torch.arange(MAX_BOARD_SIZE).repeat(MAX_BOARD_SIZE)
        self.register_buffer("rows", rows)
        self.register_buffer("cols", cols)
        deltas = torch.tensor(DIRECTION_DELTAS, dtype=torch.long)[direction] * length[:, None]
        self.register_buffer("delta_rows", deltas[:, 0])
        self.register_buffer("delta_cols", deltas[:, 1])

    def _destination_ids(self, source_ids: torch.Tensor) -> torch.Tensor:
        row = cast(torch.Tensor, self.rows)[source_ids, None]
        col = cast(torch.Tensor, self.cols)[source_ids, None]
        landing_row = (row + cast(torch.Tensor, self.delta_rows)[None, :]).clamp(
            0, MAX_BOARD_SIZE - 1
        )
        landing_col = (col + cast(torch.Tensor, self.delta_cols)[None, :]).clamp(
            0, MAX_BOARD_SIZE - 1
        )
        return landing_row * MAX_BOARD_SIZE + landing_col

    def forward(
        self,
        cells: torch.Tensor,
        nest_tokens: torch.Tensor,
        nest_ids: torch.Tensor,
        top_colors: torch.Tensor,
        heights: torch.Tensor,
        source_ids: torch.Tensor,
    ) -> torch.Tensor:
        batch, _, channels = cells.shape
        destinations = self._destination_ids(source_ids)
        source = cells.gather(1, source_ids[:, None, None].expand(-1, 1, channels))
        landing = cells.gather(1, destinations[:, :, None].expand(-1, -1, channels))
        source_color = top_colors.gather(1, source_ids[:, None]).squeeze(1)
        color_index = (source_color - 1).clamp(0, MAX_COLORS - 1)
        goal = nest_tokens.gather(1, color_index[:, None, None].expand(-1, 1, channels))
        goal_ids = nest_ids.gather(1, color_index[:, None]).squeeze(1)
        source_height = heights.gather(1, source_ids[:, None]).to(cells.dtype)
        landing_height = heights.gather(1, destinations).to(cells.dtype)
        destination_rows = cast(torch.Tensor, self.rows)[destinations]
        destination_cols = cast(torch.Tensor, self.cols)[destinations]
        goal_rows = cast(torch.Tensor, self.rows)[goal_ids]
        goal_cols = cast(torch.Tensor, self.cols)[goal_ids]
        direction = F.one_hot(cast(torch.Tensor, self.direction), 4).to(cells.dtype)
        numeric = torch.cat(
            (
                direction[None].expand(batch, -1, -1),
                (cast(torch.Tensor, self.retained).to(cells.dtype) / MAX_STACK_HEIGHT)
                .view(1, -1, 1)
                .expand(batch, -1, -1),
                (cast(torch.Tensor, self.length).to(cells.dtype) / MAX_STACK_HEIGHT)
                .view(1, -1, 1)
                .expand(batch, -1, -1),
                (source_height / MAX_STACK_HEIGHT)[:, None].expand(-1, ACTIONS_PER_SOURCE, -1),
                (landing_height / MAX_STACK_HEIGHT).unsqueeze(-1),
                (
                    (goal_rows[:, None] - destination_rows).to(cells.dtype) / MAX_BOARD_SIZE
                ).unsqueeze(-1),
                (
                    (goal_cols[:, None] - destination_cols).to(cells.dtype) / MAX_BOARD_SIZE
                ).unsqueeze(-1),
            ),
            dim=-1,
        )
        features = torch.cat(
            (
                source.expand(-1, ACTIONS_PER_SOURCE, -1),
                landing,
                goal.expand(-1, ACTIONS_PER_SOURCE, -1),
                numeric,
            ),
            dim=-1,
        )
        return self.readout(features).squeeze(-1)

    def legal_logits(
        self, context: tuple[torch.Tensor, ...], rows: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate only legal (batch row, action) pairs with the existing weights."""
        _, cells, nest_tokens, _, nest_ids, top_colors, heights = context
        sources = actions // ACTIONS_PER_SOURCE
        local = actions % ACTIONS_PER_SOURCE
        source_rows = cast(torch.Tensor, self.rows)[sources]
        source_cols = cast(torch.Tensor, self.cols)[sources]
        dest_rows = source_rows + cast(torch.Tensor, self.delta_rows)[local]
        dest_cols = source_cols + cast(torch.Tensor, self.delta_cols)[local]
        destinations = dest_rows * MAX_BOARD_SIZE + dest_cols
        colors = (top_colors[rows, sources] - 1).clamp(0, MAX_COLORS - 1)
        goals = nest_ids[rows, colors]
        dtype = cells.dtype
        numeric = torch.cat(
            (
                F.one_hot(cast(torch.Tensor, self.direction)[local], 4).to(dtype),
                (cast(torch.Tensor, self.retained)[local].to(dtype) / MAX_STACK_HEIGHT)[:, None],
                (cast(torch.Tensor, self.length)[local].to(dtype) / MAX_STACK_HEIGHT)[:, None],
                (heights[rows, sources].to(dtype) / MAX_STACK_HEIGHT)[:, None],
                (heights[rows, destinations].to(dtype) / MAX_STACK_HEIGHT)[:, None],
                ((cast(torch.Tensor, self.rows)[goals] - dest_rows).to(dtype) / MAX_BOARD_SIZE)[
                    :, None
                ],
                ((cast(torch.Tensor, self.cols)[goals] - dest_cols).to(dtype) / MAX_BOARD_SIZE)[
                    :, None
                ],
            ),
            dim=-1,
        )
        return self.readout(
            torch.cat(
                (
                    cells[rows, sources],
                    cells[rows, destinations],
                    nest_tokens[rows, colors],
                    numeric,
                ),
                dim=-1,
            )
        ).squeeze(-1)


class _SuffixDotActionHead(nn.Module):
    """Match k-dependent transported groups to destination cells, plus source bias."""

    def __init__(self, channels: int, suffix_channels: int) -> None:
        super().__init__()
        self.scale = channels**-0.5
        self.query_input = nn.Sequential(
            ModularLinear(channels + suffix_channels + 1, channels * 2),
            UnitGELU(),
            ModularLinear(channels * 2, channels),
            UnitGELU(),
        )
        self.query = ModularLinear(channels, channels, bias=False)
        self.key = ModularLinear(channels, channels, bias=False)
        self.source_bias = ModularReadoutLinear(channels, 1, bias=False)
        retained, direction, length = _action_parameter_layout()
        self.register_buffer("retained", retained)
        deltas = torch.tensor(DIRECTION_DELTAS, dtype=torch.long)[direction] * length[:, None]
        self.register_buffer("delta_rows", deltas[:, 0])
        self.register_buffer("delta_cols", deltas[:, 1])
        self.register_buffer("keep", torch.arange(MAX_STACK_HEIGHT).float() / MAX_STACK_HEIGHT)

    def forward(
        self,
        cells: torch.Tensor,
        suffixes: torch.Tensor,
        source_ids: torch.Tensor,
        keys: torch.Tensor,
    ) -> torch.Tensor:
        batch, _, channels = cells.shape
        source = cells.gather(1, source_ids[:, None, None].expand(-1, 1, channels))
        keep = cast(torch.Tensor, self.keep).to(source.dtype)[None, :, None].expand(batch, -1, -1)
        features = self.query_input(
            torch.cat((source.expand(-1, MAX_STACK_HEIGHT, -1), suffixes, keep), -1)
        )
        query = self.query(features)
        bias = self.source_bias(features).squeeze(-1)
        retained = cast(torch.Tensor, self.retained)
        rows = source_ids[:, None] // MAX_BOARD_SIZE + cast(torch.Tensor, self.delta_rows)[None]
        cols = source_ids[:, None] % MAX_BOARD_SIZE + cast(torch.Tensor, self.delta_cols)[None]
        destinations = rows.clamp(0, MAX_BOARD_SIZE - 1) * MAX_BOARD_SIZE + cols.clamp(
            0, MAX_BOARD_SIZE - 1
        )
        landing = keys.gather(1, destinations[:, :, None].expand(-1, -1, channels))
        return (query[:, retained] * landing).sum(-1).float() * self.scale + bias[
            :, retained
        ].float()


class _CandidateActionBias(nn.Module):
    """Add a candidate MLP to v10; all ablations have identical parameter shapes."""

    def __init__(self, channels: int, suffix_channels: int, mode: str) -> None:
        super().__init__()
        self.use_distance = mode in CANDIDATE_ARCHITECTURES[2:]
        self.use_nest = mode in (CANDIDATE_ARCHITECTURES[1], CANDIDATE_ARCHITECTURES[3])
        self.use_returns = mode == CANDIDATE_ARCHITECTURES[4]
        self.context_input = ModularLinear(channels + suffix_channels, channels, bias=False)
        self.numeric_input = ModularLinear(3 + MAX_COLORS * 3, channels)
        self.readout = nn.Sequential(
            UnitGELU(),
            ModularLinear(channels, channels),
            UnitGELU(),
            ModularReadoutLinear(channels, 1, bias=False),
        )

    @staticmethod
    def return_counts(
        stacks: torch.Tensor,
        nests: torch.Tensor,
        sources: torch.Tensor,
        retained: torch.Tensor,
        destinations: torch.Tensor,
    ) -> torch.Tensor:
        """Exact post-action home counts at source and landing, before applying masks."""
        sources = sources.expand_as(destinations)
        retained = retained.expand_as(destinations)
        source_stack = (
            stacks.gather(2, sources[:, None].expand(-1, MAX_STACK_HEIGHT, -1))
            .transpose(1, 2)
            .long()
        )
        destination_stack = (
            stacks.gather(2, destinations[:, None].expand(-1, MAX_STACK_HEIGHT, -1))
            .transpose(1, 2)
            .long()
        )
        source_height = source_stack.ne(0).sum(-1)
        destination_height = destination_stack.ne(0).sum(-1)
        levels = torch.arange(MAX_STACK_HEIGHT, device=stacks.device)
        source_indices = retained[..., None] - 1 - levels
        source_top = source_stack.gather(-1, source_indices.clamp(0, MAX_STACK_HEIGHT - 1))
        source_goal = nests.gather(1, sources).long()[..., None]
        source_matches = source_indices.ge(0) & source_top.eq(source_goal) & source_goal.gt(0)
        source_count = source_matches.long().cumprod(-1).sum(-1)

        flying = source_height - retained
        # Reversal makes source[k] the new top at the destination.
        flying_indices = retained[..., None] + levels
        flying_top = source_stack.gather(-1, flying_indices.clamp(0, MAX_STACK_HEIGHT - 1))
        landing_indices = destination_height[..., None] - 1 - (levels - flying[..., None])
        landing_top = destination_stack.gather(-1, landing_indices.clamp(0, MAX_STACK_HEIGHT - 1))
        destination_top = torch.where(levels < flying[..., None], flying_top, landing_top)
        destination_goal = nests.gather(1, destinations).long()[..., None]
        destination_matches = (
            (levels < (destination_height + flying)[..., None])
            & destination_top.eq(destination_goal)
            & destination_goal.gt(0)
        )
        destination_count = destination_matches.long().cumprod(-1).sum(-1)
        return torch.stack((source_count, destination_count), -1)

    def numeric_features(
        self,
        sources: torch.Tensor,
        retained: torch.Tensor,
        delta_rows: torch.Tensor,
        delta_cols: torch.Tensor,
        distances: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Shapes broadcast to (batch, candidate). Out-of-board candidates are masked later.
        rows = sources // MAX_BOARD_SIZE + delta_rows
        cols = sources % MAX_BOARD_SIZE + delta_cols
        destinations = rows.clamp(0, MAX_BOARD_SIZE - 1) * MAX_BOARD_SIZE + cols.clamp(
            0, MAX_BOARD_SIZE - 1
        )
        sources = sources.expand_as(destinations)
        retained = retained.expand_as(destinations)
        motion = torch.stack(
            (
                retained.float() / MAX_STACK_HEIGHT,
                delta_rows.expand_as(destinations).float() / MAX_BOARD_SIZE,
                delta_cols.expand_as(destinations).float() / MAX_BOARD_SIZE,
            ),
            -1,
        )
        batch, candidates = destinations.shape
        difference = torch.zeros(batch, candidates, MAX_COLORS, device=sources.device)
        flags = torch.zeros(batch, candidates, MAX_COLORS * 2, device=sources.device)
        if self.use_distance:
            before = distances.gather(2, sources[:, None].expand(-1, MAX_COLORS, -1))
            after = distances.gather(2, destinations[:, None].expand(-1, MAX_COLORS, -1))
            reachable = before.lt(MAX_BOARD_SIZE**2) & after.lt(MAX_BOARD_SIZE**2)
            difference = (
                torch.where(reachable, after - before, 0).float().transpose(1, 2) / MAX_BOARD_SIZE
            )
        if self.use_nest:
            colors = torch.arange(1, MAX_COLORS + 1, device=sources.device)
            source_nest = nests.gather(1, sources)[..., None].eq(colors)
            destination_nest = nests.gather(1, destinations)[..., None].eq(colors)
            flags = torch.cat((source_nest, destination_nest), -1).float()
        if self.use_returns:
            if stacks is None:
                raise ValueError("return-count features require board stacks")
            counts = self.return_counts(stacks, nests, sources, retained, destinations)
            # Keep v11-v14 parameter shapes and initialization; replace flags with two counts.
            flags = F.pad(counts.float() / MAX_STACK_HEIGHT, (0, MAX_COLORS * 2 - 2))
        return torch.cat((motion, difference, flags), -1)

    def forward(self, hidden: torch.Tensor, numeric: torch.Tensor) -> torch.Tensor:
        return self.readout(hidden + self.numeric_input(numeric)).squeeze(-1).float()


class _GridCellTokenEmbedding(nn.Module):
    """Add learned embeddings for grid-cell type, position, and route relation."""

    def __init__(self, channels: int, *, top_context: bool = True) -> None:
        super().__init__()
        self.top_context = top_context
        self.embedding_names = ("floor", "row", "col", "nest_color", "height")
        self.floor = ModularEmbedding(2, channels)
        self.row = ModularEmbedding(MAX_BOARD_SIZE, channels)
        self.col = ModularEmbedding(MAX_BOARD_SIZE, channels)
        self.nest_color = ModularEmbedding(MAX_COLORS + 1, channels)
        self.height = ModularEmbedding(MAX_STACK_HEIGHT + 1, channels)
        if top_context:
            self.top_color = ModularEmbedding(MAX_COLORS + 1, channels)
            self.goal_row = ModularEmbedding(2 * MAX_BOARD_SIZE, channels)
            self.goal_col = ModularEmbedding(2 * MAX_BOARD_SIZE, channels)
            self.embedding_names += ("top_color", "goal_row", "goal_col")

    def forward(
        self,
        cells: torch.Tensor,
        floor: torch.Tensor,
        nests: torch.Tensor,
        top_colors: torch.Tensor,
        heights: torch.Tensor,
        goal_delta: torch.Tensor,
        coords: torch.Tensor,
    ) -> torch.Tensor:
        row, col = coords.unbind(dim=-1)
        if not self.top_context:
            return (
                cells
                + self.floor(floor.long())
                + self.row(row[None].expand_as(floor))
                + self.col(col[None].expand_as(floor))
                + self.nest_color(nests.long().clamp(0, MAX_COLORS))
                + self.height(heights.clamp(0, MAX_STACK_HEIGHT))
            ) / (6.0**0.5)
        goal_row = torch.where(
            top_colors.gt(0), goal_delta[..., 0] + MAX_BOARD_SIZE - 1, 2 * MAX_BOARD_SIZE - 1
        )
        goal_col = torch.where(
            top_colors.gt(0), goal_delta[..., 1] + MAX_BOARD_SIZE - 1, 2 * MAX_BOARD_SIZE - 1
        )
        features = (
            cells
            + self.floor(floor.long())
            + self.row(row[None].expand_as(floor))
            + self.col(col[None].expand_as(floor))
            + self.nest_color(nests.long().clamp(0, MAX_COLORS))
            + self.top_color(top_colors.clamp(0, MAX_COLORS))
            + self.height(heights.clamp(0, MAX_STACK_HEIGHT))
            + self.goal_row(goal_row)
            + self.goal_col(goal_col)
        )
        return features / 3.0


class _ActionHistoryAttention(nn.Module):
    """Let board tokens read recent raw actions with a zero-initialized residual."""

    def __init__(self, channels: int, heads: int, history_length: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = channels // heads
        self.history_length = history_length
        self.source = ModularEmbedding(BOARD_AREA + 1, channels)
        self.parameter = ModularEmbedding(ACTIONS_PER_SOURCE + 1, channels)
        self.recency = ModularEmbedding(history_length, channels)
        self.query = ModularLinear(channels, channels, bias=False)
        self.key = ModularLinear(channels, channels, bias=False)
        self.value = ModularLinear(channels, channels, bias=False)
        self.output = ModularLinear(channels, channels, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, board_tokens: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        batch, token_count, channels = board_tokens.shape
        if history.shape != (batch, self.history_length):
            raise ValueError(
                f"history must have shape {(batch, self.history_length)}, "
                f"got {tuple(history.shape)}"
            )
        valid = history.ge(0)
        action = history.long().clamp_min(0)
        source = torch.div(action, ACTIONS_PER_SOURCE, rounding_mode="floor")
        parameter = action.remainder(ACTIONS_PER_SOURCE)
        age = torch.arange(self.history_length, device=history.device)
        action_tokens = (
            self.source(torch.where(valid, source, BOARD_AREA))
            + self.parameter(torch.where(valid, parameter, ACTIONS_PER_SOURCE))
            + self.recency(age)[None]
        )
        action_tokens = action_tokens * valid.unsqueeze(-1)
        query = self.query(board_tokens).reshape(batch, token_count, self.heads, self.head_dim)
        query = query.transpose(1, 2)
        key = self.key(action_tokens).reshape(batch, self.history_length, self.heads, self.head_dim)
        value = self.value(action_tokens).reshape(
            batch, self.history_length, self.heads, self.head_dim
        )
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        # A null token keeps attention well-defined at the start of an episode.
        empty = torch.zeros_like(key[:, :, :1])
        key = torch.cat((key, empty), dim=2)
        value = torch.cat((value, empty), dim=2)
        key_valid = torch.cat((valid, torch.ones_like(valid[:, :1])), dim=1)
        attended = _masked_attention(query, key, value, key_valid, scale=self.head_dim**-1)
        merged = attended.transpose(1, 2).reshape(batch, token_count, channels)
        return self.output(merged)


class _LocalContextFusion(nn.Module):
    """Preserve local cell information alongside the attended context."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.local_norm = nn.LayerNorm(channels)
        self.context_norm = nn.LayerNorm(channels)
        self.project = ModularLinear(channels * 2, channels)

    def forward(self, local: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.project(torch.cat((self.local_norm(local), self.context_norm(context)), -1))


class _TowerActor(nn.Module):
    def __init__(
        self,
        channels: int,
        spatial_blocks: int,
        attention_blocks: int,
        heads: int,
        *,
        all_cells: bool = False,
        history_length: int = 0,
        suffix_dot: bool = False,
        local_fusion: bool = False,
        goal_relative: bool = False,
        goal_bfs: bool = False,
        candidate_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.all_cells = all_cells
        self.suffix_dot = suffix_dot
        self.local_context_fusion = _LocalContextFusion(channels) if local_fusion else None
        self.encoder = _BoardEncoder(
            channels,
            spatial_blocks,
            sequence_channels=channels if suffix_dot else 16,
            top_passthrough=not suffix_dot,
            goal_relative=goal_relative,
            goal_bfs=goal_bfs,
        )
        self.token_input = nn.Sequential(ModularLinear(channels + 4, channels), UnitGELU())
        self.cell_token_input = (
            _GridCellTokenEmbedding(channels, top_context=not suffix_dot) if all_cells else None
        )
        self.attention = _TowerAttentionStack(channels, attention_blocks, heads)
        self.history_attention = (
            _ActionHistoryAttention(channels, heads, history_length) if history_length else None
        )
        self.source_head = nn.Sequential(
            ModularLinear(channels * 2, channels),
            UnitGELU(),
            ModularReadoutLinear(channels, 1, bias=False),
        )
        self.head: Any = (
            _SuffixDotActionHead(channels, self.encoder.tower_channels)
            if suffix_dot
            else _TowerActionHead(channels)
        )
        self.candidate_bias = (
            _CandidateActionBias(channels, self.encoder.tower_channels, candidate_mode)
            if candidate_mode is not None
            else None
        )
        self.auxiliary_heads = nn.ModuleDict()
        coords = torch.stack(
            torch.meshgrid(
                torch.arange(MAX_BOARD_SIZE), torch.arange(MAX_BOARD_SIZE), indexing="ij"
            ),
            dim=-1,
        ).reshape(BOARD_AREA, 2)
        self.register_buffer("coords", coords)
        self.register_buffer("color_ids", torch.arange(1, MAX_COLORS + 1))

    def _context(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
        history: torch.Tensor | None = None,
        goal_bfs_distances: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        spatial, heights_grid, valid_grid = self.encoder(
            floor, nests, stacks, action_mask, goal_bfs_distances
        )
        batch, channels = spatial.shape[:2]
        cells = spatial.flatten(2).transpose(1, 2)
        heights = heights_grid.flatten(1)
        tower_mask = heights.gt(0)
        stack_flat = stacks.long().reshape(batch, MAX_STACK_HEIGHT, BOARD_AREA)
        top_colors = stack_flat.gather(1, (heights - 1).clamp_min(0).unsqueeze(1)).squeeze(1)

        nests_flat = nests.reshape(batch, BOARD_AREA)
        nest_matches = nests_flat[:, None, :].eq(cast(torch.Tensor, self.color_ids)[None, :, None])
        nest_valid = nest_matches.any(dim=-1)
        nest_ids = nest_matches.to(torch.int8).argmax(dim=-1)
        nest_cells = cells.gather(1, nest_ids[:, :, None].expand(-1, -1, channels))
        coords = cast(torch.Tensor, self.coords)
        nest_type = torch.zeros(batch, MAX_COLORS, 4, dtype=cells.dtype, device=cells.device)
        nest_type[:, :, 3] = 1.0
        valid = valid_grid.flatten(1)
        global_cell = (cells * valid.unsqueeze(-1)).sum(dim=1, keepdim=True) / valid.sum(
            dim=1, keepdim=True
        ).clamp_min(1).unsqueeze(-1)
        global_type = torch.zeros(batch, 1, 4, dtype=cells.dtype, device=cells.device)
        if self.all_cells:
            if self.cell_token_input is None:
                raise RuntimeError("all-cell attention is missing its cell token projection")
            target_ids = nest_ids.gather(1, (top_colors - 1).clamp(0, MAX_COLORS - 1))
            target_coords = coords[target_ids]
            goal_delta = target_coords - coords[None]
            cell_tokens = self.cell_token_input(
                cells,
                valid.long(),
                nests_flat,
                top_colors,
                heights,
                goal_delta,
                coords,
            )
            nest_tokens = self.token_input(torch.cat((nest_cells, nest_type), dim=-1))
            global_token = self.token_input(torch.cat((global_cell, global_type), dim=-1))
            tokens = torch.cat((cell_tokens, nest_tokens, global_token), dim=1)
            token_valid = torch.cat(
                (
                    torch.ones(batch, BOARD_AREA, dtype=torch.bool, device=cells.device),
                    nest_valid,
                    torch.ones(batch, 1, dtype=torch.bool, device=cells.device),
                ),
                dim=1,
            )
            tokens = self.attention(tokens * token_valid.unsqueeze(-1), token_valid)
            if self.history_attention is not None:
                if history is None:
                    raise ValueError("history is required for a history-enabled policy")
                tokens = tokens + self.history_attention(tokens, history) * token_valid.unsqueeze(
                    -1
                )
            context_cells = tokens[:, :BOARD_AREA]
            if self.local_context_fusion is not None:
                context_cells = self.local_context_fusion(cells, context_cells)
            return (
                context_cells,
                tokens[:, BOARD_AREA : BOARD_AREA + MAX_COLORS],
                tokens[:, -1:],
                nest_ids,
                top_colors,
            )

        order = torch.argsort(tower_mask.to(torch.int8), dim=1, descending=True, stable=True)
        tower_count = int(tower_mask.sum(dim=1).amax().item())
        tower_ids = order[:, :tower_count]
        tower_valid = tower_mask.gather(1, tower_ids)
        tower_cells = cells.gather(1, tower_ids[:, :, None].expand(-1, -1, channels))
        tower_colors = top_colors.gather(1, tower_ids)
        goal_ids = nest_ids.gather(1, (tower_colors - 1).clamp(0, MAX_COLORS - 1))
        goal_delta = (coords[goal_ids] - coords[tower_ids]).to(cells.dtype) / MAX_BOARD_SIZE
        tower_type = torch.cat(
            (
                goal_delta,
                torch.ones(batch, tower_count, 1, dtype=cells.dtype, device=cells.device),
                torch.zeros(batch, tower_count, 1, dtype=cells.dtype, device=cells.device),
            ),
            dim=-1,
        )
        tokens = self.token_input(
            torch.cat(
                (
                    torch.cat((tower_cells, tower_type), dim=-1),
                    torch.cat((nest_cells, nest_type), dim=-1),
                    torch.cat((global_cell, global_type), dim=-1),
                ),
                dim=1,
            )
        )
        token_valid = torch.cat(
            (
                tower_valid,
                nest_valid,
                torch.ones(batch, 1, dtype=torch.bool, device=cells.device),
            ),
            dim=1,
        )
        tokens = self.attention(tokens * token_valid.unsqueeze(-1), token_valid)
        tower_delta = (tokens[:, :tower_count] - tower_cells) * tower_valid.unsqueeze(-1)
        cells = cells.scatter_add(1, tower_ids[:, :, None].expand(-1, -1, channels), tower_delta)
        return (
            cells,
            tokens[:, tower_count : tower_count + MAX_COLORS],
            tokens[:, -1:],
            nest_ids,
            top_colors,
        )

    def _source_logits(self, cells: torch.Tensor, global_token: torch.Tensor) -> torch.Tensor:
        return self.source_head(torch.cat((cells, global_token.expand_as(cells)), dim=-1)).squeeze(
            -1
        )

    def source_logits(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
        history: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cells, _, global_token, _, _ = self._context(floor, nests, stacks, action_mask, history)
        return self._source_logits(cells, global_token)

    def actor_context(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
        history: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        distances = bfs_distances(floor, nests) if self.encoder.goal_distance is not None else None
        cells, nest_tokens, global_token, nest_ids, top_colors = self._context(
            floor, nests, stacks, action_mask, history, distances
        )
        heights = stacks.reshape(stacks.shape[0], MAX_STACK_HEIGHT, BOARD_AREA).ne(0).sum(1)
        context = (
            self._source_logits(cells, global_token),
            cells,
            nest_tokens,
            global_token,
            nest_ids,
            top_colors,
            heights,
        )
        if self.suffix_dot:
            suffix_context = (
                *context,
                stacks.reshape(stacks.shape[0], MAX_STACK_HEIGHT, BOARD_AREA),
                cast(_SuffixDotActionHead, self.head).key(cells),
            )
            if self.encoder.goal_relative is not None:
                suffix_context = (*suffix_context, self.encoder.goal_positions(nests))
            if distances is not None:
                suffix_context = (*suffix_context, distances.flatten(2))
            if self.candidate_bias is not None:
                suffix_context = (*suffix_context, nests.flatten(1))
            return suffix_context
        return context

    def policy_logits_from_context(
        self,
        floor: torch.Tensor,
        source_ids: torch.Tensor,
        context: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del floor
        if self.suffix_dot:
            cells, heights, stacks, keys = context[1], context[6], context[7], context[8]
            colors = stacks.gather(
                2, source_ids[:, None, None].expand(-1, MAX_STACK_HEIGHT, 1)
            ).squeeze(-1)
            suffixes = self.encoder.reversed_suffixes(
                colors,
                heights.gather(1, source_ids[:, None]).squeeze(1),
                self.encoder.sequence_goal_deltas(context[9], colors, source_ids)
                if self.encoder.goal_relative is not None
                else None,
                self.encoder.sequence_goal_distances(context[10], colors, source_ids)
                if self.encoder.goal_distance is not None
                else None,
            )
            head = cast(_SuffixDotActionHead, self.head)
            logits = head(cells, suffixes, source_ids, keys)
            if self.candidate_bias is not None:
                retained = cast(torch.Tensor, head.retained)
                local_context = torch.cat(
                    (
                        cells.gather(
                            1, source_ids[:, None, None].expand(-1, 1, cells.shape[-1])
                        ).expand(-1, MAX_STACK_HEIGHT, -1),
                        suffixes,
                    ),
                    -1,
                )
                hidden = self.candidate_bias.context_input(local_context)[:, retained]
                numeric = self.candidate_bias.numeric_features(
                    source_ids[:, None],
                    retained[None],
                    cast(torch.Tensor, head.delta_rows)[None],
                    cast(torch.Tensor, head.delta_cols)[None],
                    context[10],
                    context[11],
                    context[7],
                )
                logits = logits + self.candidate_bias(hidden, numeric)
            return context[0], logits
        source_logits, cells, nest_tokens, global_token, nest_ids, top_colors, heights = context
        return source_logits, self.head(
            cells, nest_tokens, nest_ids, top_colors, heights, source_ids
        )

    def legal_logits(
        self, context: tuple[torch.Tensor, ...], rows: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        if not self.suffix_dot:
            return self.head.legal_logits(context, rows, actions)
        head = cast(_SuffixDotActionHead, self.head)
        sources = actions // ACTIONS_PER_SOURCE
        local = actions % ACTIONS_PER_SOURCE
        retained = cast(torch.Tensor, head.retained)[local]
        heights = context[6][rows, sources]
        colors = context[7][rows, :, sources]
        indices = heights[:, None] - 1 - cast(torch.Tensor, self.encoder.levels)[None]
        valid = indices >= retained[:, None]
        sequence_colors = colors.gather(1, indices.clamp_min(0)).masked_fill(~valid, 0)
        suffix = self.encoder.encode_sequence(
            sequence_colors,
            valid,
            self.encoder.sequence_goal_deltas(context[9][rows], sequence_colors, sources)
            if self.encoder.goal_relative is not None
            else None,
            self.encoder.sequence_goal_distances(context[10][rows], sequence_colors, sources)
            if self.encoder.goal_distance is not None
            else None,
        )
        source = context[1][rows, sources]
        features = head.query_input(
            torch.cat((source, suffix, (retained.to(source.dtype) / MAX_STACK_HEIGHT)[:, None]), -1)
        )
        dest_rows = sources // MAX_BOARD_SIZE + cast(torch.Tensor, head.delta_rows)[local]
        dest_cols = sources % MAX_BOARD_SIZE + cast(torch.Tensor, head.delta_cols)[local]
        keys = context[8][rows, dest_rows * MAX_BOARD_SIZE + dest_cols]
        logits = (head.query(features) * keys).sum(-1).float() * head.scale + head.source_bias(
            features
        ).squeeze(-1).float()
        if self.candidate_bias is not None:
            hidden = self.candidate_bias.context_input(torch.cat((source, suffix), -1))[:, None]
            numeric = self.candidate_bias.numeric_features(
                sources[:, None],
                retained[:, None],
                cast(torch.Tensor, head.delta_rows)[local, None],
                cast(torch.Tensor, head.delta_cols)[local, None],
                context[10][rows],
                context[11][rows],
                context[7][rows],
            )
            logits = logits + self.candidate_bias(hidden, numeric).squeeze(-1)
        return logits

    def forward(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
        source_ids: torch.Tensor,
        history: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, _ = self.forward_with_features(
            floor, nests, stacks, action_mask, source_ids, history
        )
        return logits

    def forward_with_features(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
        source_ids: torch.Tensor,
        history: torch.Tensor | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        if self.suffix_dot:
            context = self.actor_context(floor, nests, stacks, action_mask, history)
            cells = context[1]
            features = cells.transpose(1, 2).reshape(
                cells.shape[0], cells.shape[-1], MAX_BOARD_SIZE, MAX_BOARD_SIZE
            )
            return self.policy_logits_from_context(floor, source_ids, context), features
        cells, nest_tokens, global_token, nest_ids, top_colors = self._context(
            floor, nests, stacks, action_mask, history
        )
        heights = stacks.reshape(stacks.shape[0], MAX_STACK_HEIGHT, BOARD_AREA).ne(0).sum(1)
        logits = (
            self._source_logits(cells, global_token),
            self.head(cells, nest_tokens, nest_ids, top_colors, heights, source_ids),
        )
        features = cells.transpose(1, 2).reshape(
            cells.shape[0], cells.shape[-1], MAX_BOARD_SIZE, MAX_BOARD_SIZE
        )
        return logits, features


class _Critic(nn.Module):
    def __init__(
        self,
        channels: int,
        spatial_blocks: int,
        board_size: int,
        *,
        context: str = "none",
        attention_blocks: int = 2,
        attention_heads: int = 4,
        sequence_channels: int = 16,
        top_passthrough: bool = True,
        goal_relative: bool = False,
        goal_bfs: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = (
            _AttentionBoardEncoder(
                channels,
                spatial_blocks,
                board_size,
                attention_blocks=attention_blocks,
                attention_heads=attention_heads,
                attention_scaling="inverse_dim",
                sequence_channels=sequence_channels,
                top_passthrough=top_passthrough,
                goal_relative=goal_relative,
                goal_bfs=goal_bfs,
            )
            if context == "attention"
            else _BoardEncoder(
                channels,
                spatial_blocks,
                board_size,
                sequence_channels=sequence_channels,
                top_passthrough=top_passthrough,
                goal_relative=goal_relative,
                goal_bfs=goal_bfs,
            )
        )
        self.head = nn.Sequential(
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
        architecture: str = CNN_ARCHITECTURE,
        channels: int = 64,
        spatial_blocks: int = 4,
        blocks: int | None = None,
        attention_blocks: int = 2,
        attention_heads: int = 4,
        board_size: int = MAX_BOARD_SIZE,
        context: str = "none",
        history_length: int = 0,
    ) -> None:
        super().__init__()
        if architecture not in {
            CNN_ARCHITECTURE,
            TOWER_ATTENTION_ARCHITECTURE,
            GRID_TOWER_ATTENTION_ARCHITECTURE,
            SUFFIX_DOT_ARCHITECTURE,
            SUFFIX_DOT_FUSION_ARCHITECTURE,
            SUFFIX_GOAL_ARCHITECTURE,
            SUFFIX_BFS_ARCHITECTURE,
            *CANDIDATE_ARCHITECTURES,
        }:
            raise ValueError(f"unsupported AHC072 architecture: {architecture}")
        if context not in {"none", "attention"}:
            raise ValueError(f"unsupported encoder context: {context}")
        if context == "attention" and architecture != CNN_ARCHITECTURE:
            raise ValueError("cell attention context requires CNN architecture")
        if history_length < 0 or (
            history_length
            and architecture
            not in {
                GRID_TOWER_ATTENTION_ARCHITECTURE,
                SUFFIX_DOT_ARCHITECTURE,
                SUFFIX_DOT_FUSION_ARCHITECTURE,
                SUFFIX_GOAL_ARCHITECTURE,
                SUFFIX_BFS_ARCHITECTURE,
                *CANDIDATE_ARCHITECTURES,
            }
        ):
            raise ValueError("action history requires grid tower attention architecture")
        if blocks is not None:
            spatial_blocks = blocks
        if not 1 <= board_size <= MAX_BOARD_SIZE:
            raise ValueError(f"board_size must be in 1..={MAX_BOARD_SIZE}, got {board_size}")
        self.architecture = architecture
        self.context = context
        self.history_length = history_length
        cnn_board_size = board_size if architecture == CNN_ARCHITECTURE else MAX_BOARD_SIZE
        if architecture == CNN_ARCHITECTURE:
            self.policy = _Actor(
                channels,
                spatial_blocks,
                cnn_board_size,
                context=context,
                attention_blocks=attention_blocks,
                attention_heads=attention_heads,
            )
        elif architecture in {
            GRID_TOWER_ATTENTION_ARCHITECTURE,
            SUFFIX_DOT_ARCHITECTURE,
            SUFFIX_DOT_FUSION_ARCHITECTURE,
            SUFFIX_GOAL_ARCHITECTURE,
            SUFFIX_BFS_ARCHITECTURE,
            *CANDIDATE_ARCHITECTURES,
        }:
            self.policy = _TowerActor(
                channels,
                spatial_blocks,
                attention_blocks,
                attention_heads,
                all_cells=True,
                history_length=history_length,
                suffix_dot=architecture
                in {
                    SUFFIX_DOT_ARCHITECTURE,
                    SUFFIX_DOT_FUSION_ARCHITECTURE,
                    SUFFIX_GOAL_ARCHITECTURE,
                    SUFFIX_BFS_ARCHITECTURE,
                    *CANDIDATE_ARCHITECTURES,
                },
                local_fusion=architecture
                in {
                    SUFFIX_DOT_FUSION_ARCHITECTURE,
                    SUFFIX_GOAL_ARCHITECTURE,
                    SUFFIX_BFS_ARCHITECTURE,
                    *CANDIDATE_ARCHITECTURES,
                },
                goal_relative=architecture
                in {SUFFIX_GOAL_ARCHITECTURE, SUFFIX_BFS_ARCHITECTURE, *CANDIDATE_ARCHITECTURES},
                goal_bfs=architecture in {SUFFIX_BFS_ARCHITECTURE, *CANDIDATE_ARCHITECTURES},
                candidate_mode=architecture if architecture in CANDIDATE_ARCHITECTURES else None,
            )
        else:
            self.policy = _TowerActor(channels, spatial_blocks, attention_blocks, attention_heads)
        self.value = _Critic(
            channels,
            spatial_blocks,
            cnn_board_size,
            context=context,
            attention_blocks=attention_blocks,
            attention_heads=attention_heads,
            sequence_channels=channels
            if architecture
            in {
                SUFFIX_DOT_ARCHITECTURE,
                SUFFIX_DOT_FUSION_ARCHITECTURE,
                SUFFIX_GOAL_ARCHITECTURE,
                SUFFIX_BFS_ARCHITECTURE,
                *CANDIDATE_ARCHITECTURES,
            }
            else 16,
            top_passthrough=architecture
            not in {
                SUFFIX_DOT_ARCHITECTURE,
                SUFFIX_DOT_FUSION_ARCHITECTURE,
                SUFFIX_GOAL_ARCHITECTURE,
                SUFFIX_BFS_ARCHITECTURE,
                *CANDIDATE_ARCHITECTURES,
            },
            goal_relative=architecture
            in {SUFFIX_GOAL_ARCHITECTURE, SUFFIX_BFS_ARCHITECTURE, *CANDIDATE_ARCHITECTURES},
            goal_bfs=architecture in {SUFFIX_BFS_ARCHITECTURE, *CANDIDATE_ARCHITECTURES},
        )

    def forward(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
        source_ids: torch.Tensor,
        history: torch.Tensor | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        inputs = (floor, nests, stacks, action_mask)
        policy = (
            self.policy(*inputs, source_ids)
            if history is None
            else self.policy(*inputs, source_ids, history)
        )
        return policy, self.value(*inputs)

    def source_logits(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
        history: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if history is None:
            return self.policy.source_logits(floor, nests, stacks, action_mask)
        return cast(_TowerActor, self.policy).source_logits(
            floor, nests, stacks, action_mask, history
        )

    def actor_context(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
        history: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        if history is None:
            return self.policy.actor_context(floor, nests, stacks, action_mask)
        return cast(_TowerActor, self.policy).actor_context(
            floor, nests, stacks, action_mask, history
        )

    def policy_logits_from_context(
        self,
        floor: torch.Tensor,
        source_ids: torch.Tensor,
        context: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.policy.policy_logits_from_context(floor, source_ids, context)

    def policy_logits(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
        source_ids: torch.Tensor,
        history: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if history is None:
            return self.policy(floor, nests, stacks, action_mask, source_ids)
        return self.policy(floor, nests, stacks, action_mask, source_ids, history)

    def value_predictions(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.value(floor, nests, stacks, action_mask)

    def joint_action_log_probs(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
        history: torch.Tensor | None = None,
        *,
        action_chunk_size: int = 65536,
        legal_indices: tuple[torch.Tensor, torch.Tensor] | None = None,
        context_override: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Packed legal joint probabilities for the tower/grid attention actor.

        Return batch rows, raw action IDs and normalized joint log probabilities.
        No parameters or checkpoint keys are added by this inference interface.
        """
        if not isinstance(self.policy, _TowerActor):
            raise ValueError("joint action evaluation requires a tower attention actor")
        mask = action_mask.bool()
        if legal_indices is None:
            if mask.shape[-1] == COMPACT_ACTION_MASK_SIZE:
                raise ValueError("compact joint evaluation requires legal_indices")
            rows, actions = mask.nonzero(as_tuple=True)
        else:
            # Collection already has the legal IDs on CPU. Supplying them
            # avoids CUDA nonzero's host synchronization and a round trip.
            rows, actions = legal_indices
        context = (
            self.actor_context(floor, nests, stacks, action_mask, history)
            if context_override is None
            else context_override
        )
        source_mask = (
            mask[:, :BOARD_AREA]
            if mask.shape[-1] == COMPACT_ACTION_MASK_SIZE
            else mask.reshape(-1, BOARD_AREA, ACTIONS_PER_SOURCE).any(-1)
        )
        source_logp = F.log_softmax(context[0].float().masked_fill(~source_mask, -1e9), -1)
        logits = torch.cat(
            [
                self.policy.legal_logits(
                    context,
                    rows[start : start + action_chunk_size],
                    actions[start : start + action_chunk_size],
                ).float()
                for start in range(0, actions.numel(), action_chunk_size)
            ]
        )
        groups = rows * BOARD_AREA + actions // ACTIONS_PER_SOURCE
        group_count = floor.shape[0] * BOARD_AREA
        maximum = torch.full((group_count,), -torch.inf, device=logits.device)
        maximum.scatter_reduce_(0, groups, logits.detach(), reduce="amax", include_self=True)
        totals = torch.zeros_like(maximum).scatter_add(0, groups, (logits - maximum[groups]).exp())
        logp = logits - maximum[groups] - totals[groups].log()
        logp = logp + source_logp[rows, actions // ACTIONS_PER_SOURCE]
        return rows, actions, logp


__all__ = ["PPOModel"]
