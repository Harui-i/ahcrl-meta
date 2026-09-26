"""Cell-wise, embedding-based actor-critic model for AHC072."""

from __future__ import annotations

from typing import cast

import torch
import torch.nn.functional as F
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
CNN_ARCHITECTURE = "cell_stack_sequence_v4_source_conditioned"
TOWER_ATTENTION_ARCHITECTURE = "cell_stack_sequence_v5_tower_attention"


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
    """Score (destination cell, retained height) after conditioning on the source."""

    def __init__(self, channels: int, spatial_blocks: int) -> None:
        super().__init__()
        self.condition_input = ModularSequential(
            ModularLinear(channels * 2 + 3, channels),
            UnitGELU(),
        )
        self.condition_spatial = SpatialStack(channels, spatial_blocks)
        self.readout = ModularSequential(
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

    def _destination_ids(self, source_ids: torch.Tensor) -> torch.Tensor:
        rows = cast(torch.Tensor, self.source_rows)[source_ids, None]
        cols = cast(torch.Tensor, self.source_cols)[source_ids, None]
        dest_row = rows + cast(torch.Tensor, self.delta_row)[None, :]
        dest_col = cols + cast(torch.Tensor, self.delta_col)[None, :]
        # Illegal out-of-board candidates are masked by the policy distribution.
        return dest_row.clamp(0, MAX_BOARD_SIZE - 1) * MAX_BOARD_SIZE + dest_col.clamp(
            0, MAX_BOARD_SIZE - 1
        )

    def forward(
        self,
        spatial: torch.Tensor,
        floor: torch.Tensor,
        source_ids: torch.Tensor,
    ) -> torch.Tensor:
        batch, channels, _, _ = spatial.shape
        cells = spatial.flatten(2).transpose(1, 2)
        source = cells.gather(1, source_ids[:, None, None].expand(-1, 1, channels))
        source_row = cast(torch.Tensor, self.source_rows)[source_ids]
        source_col = cast(torch.Tensor, self.source_cols)[source_ids]
        row_delta = (cast(torch.Tensor, self.source_rows)[None, :] - source_row[:, None]).to(
            spatial.dtype
        ) / MAX_BOARD_SIZE
        col_delta = (cast(torch.Tensor, self.source_cols)[None, :] - source_col[:, None]).to(
            spatial.dtype
        ) / MAX_BOARD_SIZE
        marker = torch.nn.functional.one_hot(source_ids, BOARD_AREA).to(spatial.dtype)
        condition = torch.cat(
            (
                cells,
                source.expand(-1, BOARD_AREA, -1),
                marker.unsqueeze(-1),
                row_delta.unsqueeze(-1),
                col_delta.unsqueeze(-1),
            ),
            dim=-1,
        )
        conditioned = (
            self.condition_input(condition)
            .transpose(1, 2)
            .reshape(batch, channels, MAX_BOARD_SIZE, MAX_BOARD_SIZE)
        )
        conditioned = self.condition_spatial(conditioned, floor)
        cell_logits = self.readout(conditioned.flatten(2).transpose(1, 2))
        destination_ids = self._destination_ids(source_ids)
        destination_logits = cell_logits.gather(
            1, destination_ids.unsqueeze(-1).expand(-1, -1, MAX_STACK_HEIGHT)
        )
        return destination_logits.gather(
            2,
            cast(torch.Tensor, self.retained).view(1, ACTIONS_PER_SOURCE, 1).expand(batch, -1, -1),
        ).squeeze(-1)


class _Actor(nn.Module):
    def __init__(self, channels: int, spatial_blocks: int) -> None:
        super().__init__()
        self.encoder = _BoardEncoder(channels, spatial_blocks)
        self.source_head = ModularSequential(
            ModularLinear(channels * 2, channels),
            UnitGELU(),
            ModularReadoutLinear(channels, 1, bias=False),
        )
        self.head = _ActionHead(channels, spatial_blocks)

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
        spatial, _, valid = self.encoder(floor, nests, stacks, action_mask)
        return self._source_logits(spatial, valid), self.head(spatial, floor, source_ids)


class _TowerAttention(nn.Module):
    """Modula-aware, noncausal attention over tower, nest, and global tokens."""

    def __init__(self, channels: int, heads: int) -> None:
        super().__init__()
        if heads < 1 or channels % heads:
            raise ValueError("attention heads must divide channels")
        self.heads = heads
        self.head_dim = channels // heads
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
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=valid[:, None, None, :],
            dropout_p=0.0,
            is_causal=False,
            scale=1.0 / self.head_dim,
        )
        merged = attended.transpose(1, 2).reshape_as(tokens)
        return self.output(merged / 3.0) * valid.unsqueeze(-1)

    def modula_node(self, prefix: str = "") -> ModulaGraphNode:
        branches = ModulaGraphNode(
            "parallel",
            tuple(
                module_to_modula_graph(getattr(self, name), f"{prefix}.{name}" if prefix else name)
                for name in ("query", "key", "value")
            ),
        )
        output_name = f"{prefix}.output" if prefix else "output"
        return ModulaGraphNode(
            "sequence",
            (
                branches,
                ModulaGraphNode("bond", own_sensitivity=1.0 / 3.0),
                module_to_modula_graph(self.output, output_name),
            ),
        )


class _TowerAttentionBlock(nn.Module):
    def __init__(self, channels: int, heads: int, branch_scale: float) -> None:
        super().__init__()
        self.branch_scale = branch_scale
        self.attention_norm = nn.LayerNorm(channels)
        self.attention = _TowerAttention(channels, heads)
        self.feedforward_norm = nn.LayerNorm(channels)
        self.feedforward = ModularSequential(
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

    def modula_node(self, prefix: str = "") -> ModulaGraphNode:
        def branch(norm_name: str, layer_name: str) -> ModulaGraphNode:
            norm = module_to_modula_graph(
                getattr(self, norm_name), f"{prefix}.{norm_name}" if prefix else norm_name
            )
            layer = module_to_modula_graph(
                getattr(self, layer_name), f"{prefix}.{layer_name}" if prefix else layer_name
            )
            return ModulaGraphNode(
                "residual",
                (
                    ModulaGraphNode("bond", own_sensitivity=1.0 - self.branch_scale),
                    ModulaGraphNode(
                        "sequence",
                        (norm, layer, ModulaGraphNode("bond", own_sensitivity=self.branch_scale)),
                    ),
                ),
            )

        return ModulaGraphNode(
            "sequence",
            (branch("attention_norm", "attention"), branch("feedforward_norm", "feedforward")),
        )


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

    def modula_node(self, prefix: str = "") -> ModulaGraphNode:
        children = tuple(
            module_to_modula_graph(
                layer, f"{prefix}.layers.{index}" if prefix else f"layers.{index}"
            )
            for index, layer in enumerate(self.layers)
        )
        return ModulaGraphNode("tare", (ModulaGraphNode("sequence", children),), own_mass=5.0)


class _TowerActionHead(nn.Module):
    """Score all local actions from source, landing, and matching-nest tokens."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.readout = ModularSequential(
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


class _TowerActor(nn.Module):
    def __init__(
        self, channels: int, spatial_blocks: int, attention_blocks: int, heads: int
    ) -> None:
        super().__init__()
        self.encoder = _BoardEncoder(channels, spatial_blocks)
        self.token_input = ModularSequential(ModularLinear(channels + 4, channels), UnitGELU())
        self.attention = _TowerAttentionStack(channels, attention_blocks, heads)
        self.source_head = ModularSequential(
            ModularLinear(channels * 2, channels),
            UnitGELU(),
            ModularReadoutLinear(channels, 1, bias=False),
        )
        self.head = _TowerActionHead(channels)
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        spatial, heights_grid, valid_grid = self.encoder(floor, nests, stacks, action_mask)
        batch, channels = spatial.shape[:2]
        cells = spatial.flatten(2).transpose(1, 2)
        heights = heights_grid.flatten(1)
        tower_mask = heights.gt(0)
        order = torch.argsort(tower_mask.to(torch.int8), dim=1, descending=True, stable=True)
        tower_count = int(tower_mask.sum(dim=1).amax().item())
        tower_ids = order[:, :tower_count]
        tower_valid = tower_mask.gather(1, tower_ids)
        tower_cells = cells.gather(1, tower_ids[:, :, None].expand(-1, -1, channels))
        stack_flat = stacks.long().reshape(batch, MAX_STACK_HEIGHT, BOARD_AREA)
        top_colors = stack_flat.gather(1, (heights - 1).clamp_min(0).unsqueeze(1)).squeeze(1)
        tower_colors = top_colors.gather(1, tower_ids)

        nests_flat = nests.reshape(batch, BOARD_AREA)
        nest_matches = nests_flat[:, None, :].eq(cast(torch.Tensor, self.color_ids)[None, :, None])
        nest_valid = nest_matches.any(dim=-1)
        nest_ids = nest_matches.to(torch.int8).argmax(dim=-1)
        nest_cells = cells.gather(1, nest_ids[:, :, None].expand(-1, -1, channels))
        goal_ids = nest_ids.gather(1, (tower_colors - 1).clamp(0, MAX_COLORS - 1))
        coords = cast(torch.Tensor, self.coords)
        goal_delta = (coords[goal_ids] - coords[tower_ids]).to(cells.dtype) / MAX_BOARD_SIZE
        tower_type = torch.cat(
            (
                goal_delta,
                torch.ones(batch, tower_count, 1, dtype=cells.dtype, device=cells.device),
                torch.zeros(batch, tower_count, 1, dtype=cells.dtype, device=cells.device),
            ),
            dim=-1,
        )
        nest_type = torch.zeros(batch, MAX_COLORS, 4, dtype=cells.dtype, device=cells.device)
        nest_type[:, :, 3] = 1.0
        valid = valid_grid.flatten(1)
        global_cell = (cells * valid.unsqueeze(-1)).sum(dim=1, keepdim=True) / valid.sum(
            dim=1, keepdim=True
        ).clamp_min(1).unsqueeze(-1)
        global_type = torch.zeros(batch, 1, 4, dtype=cells.dtype, device=cells.device)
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
    ) -> torch.Tensor:
        cells, _, global_token, _, _ = self._context(floor, nests, stacks, action_mask)
        return self._source_logits(cells, global_token)

    def forward(
        self,
        floor: torch.Tensor,
        nests: torch.Tensor,
        stacks: torch.Tensor,
        action_mask: torch.Tensor,
        source_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cells, nest_tokens, global_token, nest_ids, top_colors = self._context(
            floor, nests, stacks, action_mask
        )
        heights = stacks.reshape(stacks.shape[0], MAX_STACK_HEIGHT, BOARD_AREA).ne(0).sum(1)
        return self._source_logits(cells, global_token), self.head(
            cells, nest_tokens, nest_ids, top_colors, heights, source_ids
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
        architecture: str = CNN_ARCHITECTURE,
        channels: int = 64,
        spatial_blocks: int = 4,
        blocks: int | None = None,
        attention_blocks: int = 2,
        attention_heads: int = 4,
    ) -> None:
        super().__init__()
        if architecture not in {CNN_ARCHITECTURE, TOWER_ATTENTION_ARCHITECTURE}:
            raise ValueError(f"unsupported AHC072 architecture: {architecture}")
        if blocks is not None:
            spatial_blocks = blocks
        self.architecture = architecture
        self.policy = (
            _Actor(channels, spatial_blocks)
            if architecture == CNN_ARCHITECTURE
            else _TowerActor(channels, spatial_blocks, attention_blocks, attention_heads)
        )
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
