"""Board, player, and global tokens for AHC061."""

import torch
import torch.nn.functional as F
from torch import nn

from ahcrl.contests.ahc061.encoder import (
    ACTION_FEATURE_DIM,
    BOARD_SIZE,
    CRITIC_FEATURE_SHAPE,
    MAX_PLAYERS,
    NUM_SPATIAL_PLANES,
    POSITION_PLANE_START,
)
from ahcrl.nn.modula import (
    ModularConv2d,
    ModularDepthwiseConv2d,
    ModularLinear,
    mark_bounded_rms_parameter,
)

CELL_COUNT = BOARD_SIZE**2
TOKEN_COUNT = CELL_COUNT + MAX_PLAYERS + 1


class RotaryAttention(nn.Module):
    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if heads <= 0 or width % (4 * heads):
            raise ValueError("width must be divisible by four times the number of heads")
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = ModularLinear(width, width * 3)
        self.output = ModularLinear(width, width)

        index = torch.arange(CELL_COUNT)
        coordinates = torch.stack((index // BOARD_SIZE, index % BOARD_SIZE), dim=1)
        inv_freq = 10000 ** (-torch.arange(self.head_dim // 4) * (4 / self.head_dim))
        angles = (coordinates.unsqueeze(-1) * inv_freq).flatten(1)
        self.register_buffer("cos", F.pad(angles.cos(), (0, 0, 0, MAX_PLAYERS + 1), value=1))
        self.register_buffer("sin", F.pad(angles.sin(), (0, 0, 0, MAX_PLAYERS + 1)))

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        even, odd = x[..., ::2], x[..., 1::2]
        cos = self.cos.to(dtype=x.dtype)
        sin = self.sin.to(dtype=x.dtype)
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    def forward(self, x: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        q, k, v = (
            self.qkv(x)
            .reshape(batch, TOKEN_COUNT, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        h = F.scaled_dot_product_attention(
            self.rotate(q), self.rotate(k), v, attn_mask=present[:, None, None, :]
        )
        return self.output(h.transpose(1, 2).reshape_as(x))


class TokenBlock(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = RotaryAttention(width, heads)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width),
            ModularLinear(width, 2 * width),
            nn.GELU(),
            ModularLinear(2 * width, width),
        )

    def forward(self, x: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x), present)
        return x + self.ffn(x)


class TokenBackbone(nn.Module):
    def __init__(self, width: int, blocks: int, heads: int, *, critic: bool = False) -> None:
        super().__init__()
        self.cell_encoder = ModularConv2d(NUM_SPATIAL_PLANES, width, 1)
        self.stem = ModularDepthwiseConv2d(width, 3, padding=1)
        self.player_encoder = ModularLinear(10, width)
        self.global_encoder = ModularLinear(7, width)
        self.player_ids = nn.Parameter(torch.empty(MAX_PLAYERS, width))
        nn.init.normal_(self.player_ids, std=0.02)
        mark_bounded_rms_parameter(self, "player_ids")
        self.critic_encoder = (
            ModularLinear(CRITIC_FEATURE_SHAPE[1], width, bias=False) if critic else None
        )
        self.blocks = nn.ModuleList(TokenBlock(width, heads) for _ in range(blocks))
        self.norm = nn.LayerNorm(width)

    def forward(
        self, planes: torch.Tensor, critic_features: torch.Tensor | None = None
    ) -> torch.Tensor:
        spatial = torch.cat((planes[:, :23], planes[:, 28:29], planes[:, 77:117]), dim=1)
        cell_grid = self.cell_encoder(spatial)
        cells = (cell_grid + F.gelu(self.stem(cell_grid))).flatten(2).transpose(1, 2)
        batch = planes.shape[0]
        player_features = torch.cat(
            (
                planes[:, 29:37, 0, 0].unsqueeze(-1),
                planes[:, 37:77, 0, 0].reshape(batch, MAX_PLAYERS, 5),
                planes[:, 122:154, 0, 0].reshape(batch, MAX_PLAYERS, 4),
            ),
            dim=-1,
        )
        players = self.player_encoder(player_features) + self.player_ids
        if self.critic_encoder is not None and critic_features is not None:
            players = players + self.critic_encoder(critic_features)
        global_features = torch.cat((planes[:, 23:28, 0, 0], planes[:, 120:122, 0, 0]), dim=1)
        global_token = self.global_encoder(global_features).unsqueeze(1)
        x = torch.cat((cells, players, global_token), dim=1)
        player_present = planes[:, POSITION_PLANE_START : POSITION_PLANE_START + MAX_PLAYERS]
        present = F.pad(player_present.flatten(2).any(dim=2), (CELL_COUNT, 1), value=True)
        for block in self.blocks:
            x = block(x, present)
        return self.norm(x)


class TokenPolicy(nn.Module):
    def __init__(self, width: int, blocks: int, heads: int) -> None:
        super().__init__()
        self.backbone = TokenBackbone(width, blocks, heads)
        self.head = nn.Sequential(
            ModularLinear(width + ACTION_FEATURE_DIM, width), nn.GELU(), ModularLinear(width, 1)
        )

    def forward(self, x: torch.Tensor, action_features: torch.Tensor | None = None) -> torch.Tensor:
        cells = self.backbone(x)[:, :CELL_COUNT]
        if action_features is None:
            actions = cells.new_zeros((cells.shape[0], CELL_COUNT, ACTION_FEATURE_DIM))
        else:
            actions = action_features.flatten(2).transpose(1, 2)
        return self.head(torch.cat((cells, actions), dim=-1)).squeeze(-1)

    @torch.no_grad()
    def trunk_feature_norm_stats(self, x: torch.Tensor) -> dict[str, float]:
        norm = self.backbone(x)[:, :CELL_COUNT].float().norm(dim=-1)
        return {
            "trunk_feature_norm_mean": float(norm.mean()),
            "trunk_feature_norm_std": float(norm.std(unbiased=False)),
            "trunk_feature_norm_max": float(norm.max()),
        }


class TokenValue(nn.Module):
    def __init__(self, width: int, blocks: int, heads: int) -> None:
        super().__init__()
        self.backbone = TokenBackbone(width, blocks, heads, critic=True)
        self.head = nn.Sequential(ModularLinear(width, width), nn.GELU(), ModularLinear(width, 1))

    def forward(self, x: torch.Tensor, critic_features: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.backbone(x, critic_features)[:, -1])
