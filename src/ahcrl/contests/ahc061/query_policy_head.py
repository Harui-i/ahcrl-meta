import math

import torch
from torch import nn

from ahcrl.contests.ahc061.encoder import ACTION_FEATURE_DIM, POSITION_PLANE_START
from ahcrl.nn.modula import ModularLinear, ModularReadoutLinear


class QueryPolicyHead(nn.Module):
    """State-dependent global query x action-feature key head with QK-Norm and residual readout."""

    def __init__(
        self,
        channels: int,
        action_feature_dim: int = ACTION_FEATURE_DIM,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.action_feature_dim = action_feature_dim
        self.scale = 1.0 / math.sqrt(float(channels))
        # Use AdaptiveMaxPool2d instead of BF16 amax to avoid compiled backward NaN.
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.query_mlp = nn.Sequential(
            ModularLinear(channels * 3, channels * 2),
            nn.GELU(),
            ModularLinear(channels * 2, channels),
        )
        self.query_norm = nn.LayerNorm(channels)
        self.key_mlp = nn.Sequential(
            ModularLinear(channels + action_feature_dim, channels),
            nn.GELU(),
            ModularLinear(channels, channels),
        )
        self.rel_proj = ModularLinear(channels, channels)
        self.key_norm = nn.LayerNorm(channels)
        self.readout = ModularReadoutLinear(channels, 1, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        raw_planes: torch.Tensor,
        action_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if action_features is None:
            action_features = torch.zeros(
                (h.shape[0], self.action_feature_dim, h.shape[2], h.shape[3]),
                device=h.device,
                dtype=h.dtype,
            )
            legal = torch.ones(
                (h.shape[0], h.shape[2], h.shape[3], 1),
                device=h.device,
                dtype=h.dtype,
            )
        else:
            # Channels 4..9 are the 5 mutually exclusive action-type flags (sum == 1 iff legal).
            legal = (
                action_features[:, 4:9].sum(dim=1).clamp(0.0, 1.0).unsqueeze(-1).to(dtype=h.dtype)
            )
        avg_h = h.mean(dim=(-2, -1))
        max_h = self.max_pool(h).flatten(1)
        pos0_mask = raw_planes[:, POSITION_PLANE_START : POSITION_PLANE_START + 1].to(dtype=h.dtype)
        pos0_h = (h * pos0_mask).sum(dim=(-2, -1))
        global_ctx = torch.cat((avg_h, max_h, pos0_h), dim=1)
        query = self.query_norm(self.query_mlp(global_ctx))

        action_in = torch.cat((h, action_features.to(dtype=h.dtype)), dim=1).permute(0, 2, 3, 1)
        key = self.key_mlp(action_in)
        legal_count = legal.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
        legal_mean = (key * legal).sum(dim=(1, 2), keepdim=True) / legal_count
        key = self.key_norm(key + self.rel_proj(key - legal_mean))

        dot_logits = (key * query[:, None, None, :]).sum(dim=-1) * self.scale
        res_logits = self.readout(key).squeeze(-1)
        return (dot_logits + res_logits).flatten(1)
