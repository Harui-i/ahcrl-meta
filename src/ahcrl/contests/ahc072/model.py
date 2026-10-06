"""Cell-wise, embedding-based actor-critic model for AHC072."""

from __future__ import annotations

from typing import cast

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
ARCHITECTURE = "cell_stack_sequence_v15_candidate_motion_distance_returns"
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

    def __init__(self, channels: int, blocks: int, board_size: int = MAX_BOARD_SIZE) -> None:
        super().__init__()
        self.board_size = board_size
        self.sequence_channels = channels
        self.tower_channels = channels * 2
        sequence_channels = channels
        self.floor_embedding = ModularEmbedding(2, 8)
        self.nest_embedding = ModularEmbedding(MAX_COLORS + 1, 16)
        self.slime_embedding = ModularEmbedding(MAX_COLORS + 1, sequence_channels)
        self.level_embedding = ModularEmbedding(MAX_STACK_HEIGHT, sequence_channels)
        self.goal_relative = nn.Sequential(
            ModularLinear(2, sequence_channels, bias=False),
            UnitGELU(),
            ModularLinear(sequence_channels, sequence_channels, bias=False),
        )
        self.goal_distance = nn.Sequential(
            ModularLinear(2, sequence_channels, bias=False),
            UnitGELU(),
            ModularLinear(sequence_channels, sequence_channels, bias=False),
        )
        self.cell_goal_distance = nn.Sequential(
            ModularLinear(MAX_COLORS * 2, channels, bias=False),
            UnitGELU(),
            ModularLinear(channels, channels, bias=False),
        )
        self.stack_sequence = SequenceStack(sequence_channels, blocks=2)
        self.cell_encoder = nn.Sequential(
            ModularLinear(
                8 + 16 + self.tower_channels + 5,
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
        if goal_deltas is None:
            raise ValueError("goal-relative sequences require per-slime goal deltas")
        features = features + self.goal_relative(
            (goal_deltas.float() / MAX_BOARD_SIZE).to(features.dtype)
        )
        if goal_distances is None:
            raise ValueError("BFS sequences require per-slime goal distances")
        features = features + self.goal_distance(
            distance_features(goal_distances).to(features.dtype)
        )
        features = self.stack_sequence(features, valid)
        masked = features * valid.unsqueeze(-1).to(features.dtype)
        total = masked.sum(dim=1)
        # FP32 also keeps Inductor's amax backward tie comparisons consistent
        # with the reduction. See docs/torch_compile_max_pooling.md.
        maximum = (
            features.float()
            .masked_fill(~valid.unsqueeze(-1), torch.finfo(torch.float32).min)
            .amax(dim=1)
            .to(features.dtype)
        )
        maximum = torch.where(valid.any(dim=1, keepdim=True), maximum, 0.0)
        pooled = {
            "mean": total / valid.sum(dim=1, keepdim=True).clamp_min(1),
            "sum": total / MAX_STACK_HEIGHT,
            "max": maximum,
        }
        return torch.cat((pooled["mean"], pooled["max"]), dim=-1)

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
        positions = self.goal_positions(nests)
        goals = positions.gather(
            1, colors.permute(0, 2, 1).reshape(batch, -1)[..., None].expand(-1, -1, 2)
        ).reshape(batch, floor_area, MAX_STACK_HEIGHT, 2)
        ids = torch.arange(floor_area, device=device)
        origins = torch.stack((ids // board_size, ids % board_size), -1)
        goal_deltas = (goals - origins[None, :, None]).reshape(-1, MAX_STACK_HEIGHT, 2)
        sequence_distances = None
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

        tower = stack_features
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
        numeric.append(heights.to(feature_dtype) / MAX_STACK_HEIGHT)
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
        assert goal_bfs_distances is not None
        cell_distances = goal_bfs_distances.reshape(batch, MAX_COLORS, floor_area).transpose(1, 2)
        cells = cells + self.cell_goal_distance(
            distance_features(cell_distances).flatten(2).to(cells.dtype)
        )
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

    def __init__(self, channels: int, heads: int) -> None:
        super().__init__()
        if heads < 1 or channels % heads:
            raise ValueError("attention heads must divide channels")
        self.heads = heads
        self.head_dim = channels // heads
        self.logit_scale = self.head_dim**-1.0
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
    def __init__(self, channels: int, heads: int, branch_scale: float) -> None:
        super().__init__()
        self.branch_scale = branch_scale
        self.attention_norm = nn.LayerNorm(channels)
        self.attention = _TowerAttention(channels, heads)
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
    def __init__(self, channels: int, blocks: int, heads: int) -> None:
        super().__init__()
        if blocks < 1:
            raise ValueError("attention blocks must be positive")
        self.layers = nn.ModuleList(
            _TowerAttentionBlock(channels, heads, 1.0 / (2 * blocks)) for _ in range(blocks)
        )

    def forward(self, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            tokens = layer(tokens, valid)
        return tokens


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
    """Score candidate motion, all-color distance deltas, and exact home counts."""

    def __init__(self, channels: int, suffix_channels: int) -> None:
        super().__init__()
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
        before = distances.gather(2, sources[:, None].expand(-1, MAX_COLORS, -1))
        after = distances.gather(2, destinations[:, None].expand(-1, MAX_COLORS, -1))
        reachable = before.lt(MAX_BOARD_SIZE**2) & after.lt(MAX_BOARD_SIZE**2)
        difference = (
            torch.where(reachable, after - before, 0).float().transpose(1, 2) / MAX_BOARD_SIZE
        )
        if stacks is None:
            raise ValueError("return-count features require board stacks")
        counts = self.return_counts(stacks, nests, sources, retained, destinations)
        # Preserve the existing v15 checkpoint layout (two counts and 22 reserved zeros).
        flags = F.pad(counts.float() / MAX_STACK_HEIGHT, (0, MAX_COLORS * 2 - 2))
        return torch.cat((motion, difference, flags), -1)

    def forward(self, hidden: torch.Tensor, numeric: torch.Tensor) -> torch.Tensor:
        return (
            self.readout(hidden + self.numeric_input(numeric.to(hidden.dtype))).squeeze(-1).float()
        )


class _GridCellTokenEmbedding(nn.Module):
    """Add learned embeddings for grid-cell type, position, and route relation."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.floor = ModularEmbedding(2, channels)
        self.row = ModularEmbedding(MAX_BOARD_SIZE, channels)
        self.col = ModularEmbedding(MAX_BOARD_SIZE, channels)
        self.nest_color = ModularEmbedding(MAX_COLORS + 1, channels)
        self.height = ModularEmbedding(MAX_STACK_HEIGHT + 1, channels)

    def forward(
        self,
        cells: torch.Tensor,
        floor: torch.Tensor,
        nests: torch.Tensor,
        heights: torch.Tensor,
        coords: torch.Tensor,
    ) -> torch.Tensor:
        row, col = coords.unbind(dim=-1)
        return (
            cells
            + self.floor(floor.long())
            + self.row(row[None].expand_as(floor))
            + self.col(col[None].expand_as(floor))
            + self.nest_color(nests.long().clamp(0, MAX_COLORS))
            + self.height(heights.clamp(0, MAX_STACK_HEIGHT))
        ) / (6.0**0.5)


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
        history_length: int = 0,
    ) -> None:
        super().__init__()
        self.local_context_fusion = _LocalContextFusion(channels)
        self.encoder = _BoardEncoder(channels, spatial_blocks)
        self.token_input = nn.Sequential(ModularLinear(channels + 4, channels), UnitGELU())
        self.cell_token_input = _GridCellTokenEmbedding(channels)
        self.attention = _TowerAttentionStack(channels, attention_blocks, heads)
        self.history_attention = (
            _ActionHistoryAttention(channels, heads, history_length) if history_length else None
        )
        self.source_head = nn.Sequential(
            ModularLinear(channels * 2, channels),
            UnitGELU(),
            ModularReadoutLinear(channels, 1, bias=False),
        )
        self.head = _SuffixDotActionHead(channels, self.encoder.tower_channels)
        self.candidate_bias = _CandidateActionBias(channels, self.encoder.tower_channels)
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
        cell_tokens = self.cell_token_input(
            cells,
            valid.long(),
            nests_flat,
            heights,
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
            tokens = tokens + self.history_attention(tokens, history) * token_valid.unsqueeze(-1)
        context_cells = tokens[:, :BOARD_AREA]
        context_cells = self.local_context_fusion(cells, context_cells)
        return (
            context_cells,
            tokens[:, BOARD_AREA : BOARD_AREA + MAX_COLORS],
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
        distances = bfs_distances(floor, nests)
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
        suffix_context = (
            *context,
            stacks.reshape(stacks.shape[0], MAX_STACK_HEIGHT, BOARD_AREA),
            cast(_SuffixDotActionHead, self.head).key(cells),
        )
        suffix_context = (*suffix_context, self.encoder.goal_positions(nests))
        if distances is not None:
            suffix_context = (*suffix_context, distances.flatten(2))
        suffix_context = (*suffix_context, nests.flatten(1))
        return suffix_context

    def policy_logits_from_context(
        self,
        floor: torch.Tensor,
        source_ids: torch.Tensor,
        context: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del floor
        cells, heights, stacks, keys = context[1], context[6], context[7], context[8]
        colors = stacks.gather(
            2, source_ids[:, None, None].expand(-1, MAX_STACK_HEIGHT, 1)
        ).squeeze(-1)
        suffixes = self.encoder.reversed_suffixes(
            colors,
            heights.gather(1, source_ids[:, None]).squeeze(1),
            self.encoder.sequence_goal_deltas(context[9], colors, source_ids),
            self.encoder.sequence_goal_distances(context[10], colors, source_ids),
        )
        head = cast(_SuffixDotActionHead, self.head)
        logits = head(cells, suffixes, source_ids, keys)
        retained = cast(torch.Tensor, head.retained)
        local_context = torch.cat(
            (
                cells.gather(1, source_ids[:, None, None].expand(-1, 1, cells.shape[-1])).expand(
                    -1, MAX_STACK_HEIGHT, -1
                ),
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

    def legal_logits(
        self, context: tuple[torch.Tensor, ...], rows: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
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
            self.encoder.sequence_goal_deltas(context[9][rows], sequence_colors, sources),
            self.encoder.sequence_goal_distances(context[10][rows], sequence_colors, sources),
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
        context = self.actor_context(floor, nests, stacks, action_mask, history)
        cells = context[1]
        features = cells.transpose(1, 2).reshape(
            cells.shape[0], cells.shape[-1], MAX_BOARD_SIZE, MAX_BOARD_SIZE
        )
        return self.policy_logits_from_context(floor, source_ids, context), features


class _Critic(nn.Module):
    def __init__(
        self, channels: int, spatial_blocks: int, board_size: int = MAX_BOARD_SIZE
    ) -> None:
        super().__init__()
        self.encoder = _BoardEncoder(channels, spatial_blocks, board_size)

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
        # Keep the max reduction and its backward comparisons in FP32. Inductor
        # can fuse the preceding BF16 operations into this reduction; comparing
        # their unrounded values with a rounded BF16 maximum can lose every
        # maximizer, divide by zero in the tie-count backward, and produce NaNs.
        # See docs/torch_compile_max_pooling.md; do not move .float() after amax.
        maximum = (
            flat.float()
            .masked_fill(valid_flat[:, None] <= 0, torch.finfo(torch.float32).min)
            .amax(-1)
            .to(flat.dtype)
        )
        global_counts = heights.sum(dim=(1, 2), keepdim=False).to(spatial.dtype).unsqueeze(-1)
        global_counts = global_counts / BOARD_AREA
        return self.head(torch.cat((average, maximum, global_counts), dim=-1)).squeeze(-1)


class PPOModel(nn.Module):
    """Independent actor and critic over AHC072's structured observations."""

    ACTION_COUNT = ACTION_COUNT

    def __init__(
        self,
        *,
        architecture: str = ARCHITECTURE,
        channels: int = 64,
        spatial_blocks: int = 2,
        blocks: int | None = None,
        attention_blocks: int = 2,
        attention_heads: int = 4,
        board_size: int = MAX_BOARD_SIZE,
        context: str = "none",
        history_length: int = 0,
    ) -> None:
        super().__init__()
        if architecture != ARCHITECTURE:
            raise ValueError(f"unsupported AHC072 architecture: {architecture}; use {ARCHITECTURE}")
        if context != "none":
            raise ValueError("v15 uses its own board attention; model_context must be none")
        if history_length < 0:
            raise ValueError("history_length must be nonnegative")
        if board_size != MAX_BOARD_SIZE:
            raise ValueError("v15 uses the full padded 20x20 board")
        if blocks is not None:
            spatial_blocks = blocks
        self.architecture = architecture
        self.context = context
        self.history_length = history_length
        self.policy = _TowerActor(
            channels,
            spatial_blocks,
            attention_blocks,
            attention_heads,
            history_length=history_length,
        )
        self.value = _Critic(channels, spatial_blocks)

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
