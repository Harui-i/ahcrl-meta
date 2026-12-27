"""Ready-to-use, Modula-compatible, TorchScript-traceable Actor-Critic templates."""

from __future__ import annotations

import torch
from torch import nn

from ahcrl.nn.blocks import TransformerEncoder
from ahcrl.nn.components import Coord2dConcat, GlobalMeanMaxPool, ModularRMSNorm
from ahcrl.nn.fusion_blocks import ResidualMLPStack, UnitGELU
from ahcrl.nn.modula import ModularLinear, ModularReadoutConv2d, ModularReadoutLinear
from ahcrl.nn.trunk import make_trunk

__all__ = [
    "GridActorCritic",
    "GridPolicy",
    "GridValue",
    "MLPActorCritic",
    "MLPPolicy",
    "MLPValue",
    "SetTransformerActorCritic",
    "SetTransformerPolicy",
    "SetTransformerValue",
]


class _GridEncoder(nn.Module):
    def __init__(
        self,
        *,
        board_channels: int,
        height: int,
        width: int,
        channels: int,
        blocks: int,
        global_dim: int = 0,
        add_coords: bool = True,
        kernel_size: int = 3,
        global_context: bool = False,
        grid_attention: bool = False,
    ) -> None:
        super().__init__()
        self.global_dim = global_dim
        self.coords = Coord2dConcat(height, width) if add_coords else None
        in_channels = board_channels + (2 if add_coords else 0) + global_dim
        self.trunk = make_trunk(
            in_channels=in_channels,
            channels=channels,
            blocks=blocks,
            kernel_size=kernel_size,
            global_context=global_context,
            grid_attention=grid_attention,
        )

    def forward(self, board: torch.Tensor, global_feat: torch.Tensor | None = None) -> torch.Tensor:
        x = board.float()
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if self.coords is not None:
            x = self.coords(x)
        if self.global_dim > 0:
            if global_feat is None:
                raise ValueError("global_feat is required when global_dim > 0")
            g = global_feat.float()[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
            x = torch.cat((x, g), dim=1)
        return self.trunk(x)


class GridPolicy(nn.Module):
    """ConvNeXt policy supporting per-cell actions, global actions, or both."""

    def __init__(
        self,
        *,
        board_channels: int,
        height: int,
        width: int,
        channels: int = 64,
        blocks: int = 4,
        per_cell_actions: int = 1,
        global_actions: int = 0,
        global_dim: int = 0,
        add_coords: bool = True,
        kernel_size: int = 3,
        global_context: bool = False,
        grid_attention: bool = False,
    ) -> None:
        super().__init__()
        if (
            per_cell_actions < 0
            or global_actions < 0
            or (per_cell_actions == 0 and global_actions == 0)
        ):
            raise ValueError("at least one of per_cell_actions or global_actions must be positive")
        self.per_cell_actions = per_cell_actions
        self.global_actions = global_actions
        self.global_dim = global_dim
        self.encoder = _GridEncoder(
            board_channels=board_channels,
            height=height,
            width=width,
            channels=channels,
            blocks=blocks,
            global_dim=global_dim,
            add_coords=add_coords,
            kernel_size=kernel_size,
            global_context=global_context,
            grid_attention=grid_attention,
        )
        self.spatial_head = (
            ModularReadoutConv2d(channels, per_cell_actions, kernel_size=1, bias=False)
            if per_cell_actions > 0
            else None
        )
        self.pool = GlobalMeanMaxPool() if global_actions > 0 else None
        self.global_head = (
            nn.Sequential(
                ModularLinear(channels * 2 + global_dim, channels),
                UnitGELU(),
                ModularReadoutLinear(channels, global_actions, bias=False),
            )
            if global_actions > 0
            else None
        )

    def forward(self, board: torch.Tensor, global_feat: torch.Tensor | None = None) -> torch.Tensor:
        features = self.encoder(board, global_feat)
        parts: list[torch.Tensor] = []
        if self.spatial_head is not None:
            parts.append(self.spatial_head(features).flatten(1))
        if self.global_head is not None and self.pool is not None:
            pooled = self.pool(features)
            if self.global_dim > 0 and global_feat is not None:
                pooled = torch.cat((pooled, global_feat.float()), dim=1)
            parts.append(self.global_head(pooled))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


class GridValue(nn.Module):
    """Independent ConvNeXt critic for 2D grid environments."""

    def __init__(
        self,
        *,
        board_channels: int,
        height: int,
        width: int,
        channels: int = 64,
        blocks: int = 4,
        global_dim: int = 0,
        add_coords: bool = True,
        kernel_size: int = 3,
        global_context: bool = False,
        grid_attention: bool = False,
    ) -> None:
        super().__init__()
        self.global_dim = global_dim
        self.encoder = _GridEncoder(
            board_channels=board_channels,
            height=height,
            width=width,
            channels=channels,
            blocks=blocks,
            global_dim=global_dim,
            add_coords=add_coords,
            kernel_size=kernel_size,
            global_context=global_context,
            grid_attention=grid_attention,
        )
        self.pool = GlobalMeanMaxPool()
        self.head = nn.Sequential(
            ModularLinear(channels * 2 + global_dim, channels),
            UnitGELU(),
            ModularReadoutLinear(channels, 1, bias=False),
        )

    def forward(self, board: torch.Tensor, global_feat: torch.Tensor | None = None) -> torch.Tensor:
        features = self.encoder(board, global_feat)
        pooled = self.pool(features)
        if self.global_dim > 0 and global_feat is not None:
            pooled = torch.cat((pooled, global_feat.float()), dim=1)
        return self.head(pooled).squeeze(-1)


class GridActorCritic(nn.Module):
    """Separate Policy/Value ConvNeXt Actor-Critic for 2D grid AHCs."""

    def __init__(
        self,
        *,
        board_channels: int,
        height: int,
        width: int,
        channels: int = 64,
        blocks: int = 4,
        per_cell_actions: int = 1,
        global_actions: int = 0,
        global_dim: int = 0,
        add_coords: bool = True,
        kernel_size: int = 3,
        global_context: bool = False,
        grid_attention: bool = False,
        obs_keys: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()
        self.obs_keys = (
            obs_keys
            if obs_keys is not None
            else (("board", "global") if global_dim > 0 else ("board",))
        )
        self.policy = GridPolicy(
            board_channels=board_channels,
            height=height,
            width=width,
            channels=channels,
            blocks=blocks,
            per_cell_actions=per_cell_actions,
            global_actions=global_actions,
            global_dim=global_dim,
            add_coords=add_coords,
            kernel_size=kernel_size,
            global_context=global_context,
            grid_attention=grid_attention,
        )
        self.value = GridValue(
            board_channels=board_channels,
            height=height,
            width=width,
            channels=channels,
            blocks=blocks,
            global_dim=global_dim,
            add_coords=add_coords,
            kernel_size=kernel_size,
            global_context=global_context,
            grid_attention=grid_attention,
        )

    def forward(
        self, board: torch.Tensor, global_feat: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.policy(board, global_feat), self.value(board, global_feat)


class _SetTrunk(nn.Module):
    def __init__(
        self,
        *,
        token_dim: int,
        channels: int,
        blocks: int,
        num_heads: int = 4,
        global_dim: int = 0,
        expansion: int = 2,
    ) -> None:
        super().__init__()
        self.global_dim = global_dim
        self.token_embed = ModularLinear(token_dim, channels)
        self.global_embed = ModularLinear(global_dim, channels) if global_dim > 0 else None
        self.encoder = TransformerEncoder(
            channels=channels,
            blocks=blocks,
            num_heads=num_heads,
            expansion=expansion,
        )

    def forward(
        self, tokens: torch.Tensor, global_feat: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.token_embed(tokens.float())
        if self.global_embed is not None:
            if global_feat is None:
                raise ValueError("global_feat is required when global_dim > 0")
            g = self.global_embed(global_feat.float()).unsqueeze(1)
            encoded = self.encoder(torch.cat((h, g), dim=1))
            return encoded[:, :-1], encoded[:, -1]
        encoded = self.encoder(h)
        return encoded, encoded.mean(dim=1)


class SetTransformerPolicy(nn.Module):
    """Permutation-equivariant Transformer policy for entity/set/graph AHCs."""

    def __init__(
        self,
        *,
        token_dim: int,
        channels: int = 64,
        blocks: int = 2,
        num_heads: int = 4,
        per_token_actions: int = 1,
        global_actions: int = 0,
        global_dim: int = 0,
        expansion: int = 2,
    ) -> None:
        super().__init__()
        if (
            per_token_actions < 0
            or global_actions < 0
            or (per_token_actions == 0 and global_actions == 0)
        ):
            raise ValueError("at least one of per_token_actions or global_actions must be positive")
        self.trunk = _SetTrunk(
            token_dim=token_dim,
            channels=channels,
            blocks=blocks,
            num_heads=num_heads,
            global_dim=global_dim,
            expansion=expansion,
        )
        self.token_head = (
            ModularReadoutLinear(channels, per_token_actions, bias=False)
            if per_token_actions > 0
            else None
        )
        self.global_head = (
            ModularReadoutLinear(channels, global_actions, bias=False)
            if global_actions > 0
            else None
        )

    def forward(
        self, tokens: torch.Tensor, global_feat: torch.Tensor | None = None
    ) -> torch.Tensor:
        token_h, global_h = self.trunk(tokens, global_feat)
        parts: list[torch.Tensor] = []
        if self.token_head is not None:
            parts.append(self.token_head(token_h).flatten(1))
        if self.global_head is not None:
            parts.append(self.global_head(global_h))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


class SetTransformerValue(nn.Module):
    """Independent Transformer critic for entity/set/graph AHCs."""

    def __init__(
        self,
        *,
        token_dim: int,
        channels: int = 64,
        blocks: int = 2,
        num_heads: int = 4,
        global_dim: int = 0,
        expansion: int = 2,
    ) -> None:
        super().__init__()
        self.trunk = _SetTrunk(
            token_dim=token_dim,
            channels=channels,
            blocks=blocks,
            num_heads=num_heads,
            global_dim=global_dim,
            expansion=expansion,
        )
        self.head = ModularReadoutLinear(channels, 1, bias=False)

    def forward(
        self, tokens: torch.Tensor, global_feat: torch.Tensor | None = None
    ) -> torch.Tensor:
        _, global_h = self.trunk(tokens, global_feat)
        return self.head(global_h).squeeze(-1)


class SetTransformerActorCritic(nn.Module):
    """Separate Policy/Value Transformer Actor-Critic for entity/set AHCs."""

    def __init__(
        self,
        *,
        token_dim: int,
        channels: int = 64,
        blocks: int = 2,
        num_heads: int = 4,
        per_token_actions: int = 1,
        global_actions: int = 0,
        global_dim: int = 0,
        expansion: int = 2,
        obs_keys: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()
        self.obs_keys = (
            obs_keys
            if obs_keys is not None
            else (("tokens", "global") if global_dim > 0 else ("tokens",))
        )
        self.policy = SetTransformerPolicy(
            token_dim=token_dim,
            channels=channels,
            blocks=blocks,
            num_heads=num_heads,
            per_token_actions=per_token_actions,
            global_actions=global_actions,
            global_dim=global_dim,
            expansion=expansion,
        )
        self.value = SetTransformerValue(
            token_dim=token_dim,
            channels=channels,
            blocks=blocks,
            num_heads=num_heads,
            global_dim=global_dim,
            expansion=expansion,
        )

    def forward(
        self, tokens: torch.Tensor, global_feat: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.policy(tokens, global_feat), self.value(tokens, global_feat)


class MLPPolicy(nn.Module):
    """Fast Residual-MLP policy for flat vector observations."""

    def __init__(
        self, *, obs_dim: int, action_dim: int, channels: int = 128, blocks: int = 2
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ModularLinear(obs_dim, channels),
            UnitGELU(),
            ResidualMLPStack(channels, blocks),
            ModularRMSNorm(channels),
            ModularReadoutLinear(channels, action_dim, bias=False),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs.float())


class MLPValue(nn.Module):
    """Independent Residual-MLP critic for flat vector observations."""

    def __init__(self, *, obs_dim: int, channels: int = 128, blocks: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ModularLinear(obs_dim, channels),
            UnitGELU(),
            ResidualMLPStack(channels, blocks),
            ModularRMSNorm(channels),
            ModularReadoutLinear(channels, 1, bias=False),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs.float()).squeeze(-1)


class MLPActorCritic(nn.Module):
    """Separate Policy/Value Residual-MLP Actor-Critic for flat observations."""

    def __init__(
        self,
        *,
        obs_dim: int,
        action_dim: int,
        channels: int = 128,
        blocks: int = 2,
        obs_keys: tuple[str, ...] = ("obs",),
    ) -> None:
        super().__init__()
        self.obs_keys = obs_keys
        self.policy = MLPPolicy(
            obs_dim=obs_dim, action_dim=action_dim, channels=channels, blocks=blocks
        )
        self.value = MLPValue(obs_dim=obs_dim, channels=channels, blocks=blocks)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.policy(obs), self.value(obs)
