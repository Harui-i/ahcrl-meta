"""Reusable PyTorch neural network blocks."""

import torch
from jaxtyping import Float
from torch import nn
from torch.nn import functional as F

from ahcrl.nn.modula import (
    DEFAULT_LAYER_SCALE_RADIUS,
    ModularDepthwiseConv2d,
    ModularLinear,
    mark_bounded_diagonal_parameter,
)

__all__ = ["ConvNeXtBlock", "GridAttentionBlock"]


class ConvNeXtBlock(nn.Module):
    """Shape-preserving ConvNeXt block for 2D convolutional features."""

    def __init__(
        self,
        channels: int,
        *,
        expansion: int = 4,
        kernel_size: int = 3,
        layer_scale_init: float = 1e-6,
        residual_branch_scale: float = 1.0,
        global_context: bool = False,
    ) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")
        if expansion <= 0:
            raise ValueError(f"expansion must be positive, got {expansion}")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
        if layer_scale_init < 0.0:
            raise ValueError(f"layer_scale_init must be non-negative, got {layer_scale_init}")
        if not 0.0 < residual_branch_scale <= 1.0:
            raise ValueError(
                f"residual_branch_scale must be in (0, 1], got {residual_branch_scale}"
            )

        self.depthwise = ModularDepthwiseConv2d(
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.norm = nn.LayerNorm(channels)
        hidden_channels = channels * expansion
        self.pointwise = nn.Sequential(
            ModularLinear(channels, hidden_channels),
            nn.GELU(),
            ModularLinear(hidden_channels, channels),
        )
        self.global_context = global_context
        if global_context:
            gc_hidden = max(16, channels // 2)
            # Use AdaptiveMaxPool2d instead of BF16 amax to avoid compiled backward NaN.
            self.gc_max_pool = nn.AdaptiveMaxPool2d(1)
            self.gc_mlp = nn.Sequential(
                ModularLinear(channels * 2, gc_hidden),
                nn.GELU(),
                ModularLinear(gc_hidden, channels),
            )
        self.layer_scale = nn.Parameter(torch.full((channels,), layer_scale_init))
        self.residual_branch_scale = residual_branch_scale
        mark_bounded_diagonal_parameter(
            self,
            "layer_scale",
            radius=DEFAULT_LAYER_SCALE_RADIUS,
            center=0.0,
        )

    def forward(
        self, x: Float[torch.Tensor, "batch channels H W"]
    ) -> Float[torch.Tensor, "batch channels H W"]:
        residual = x
        y = self.depthwise(x)
        if self.global_context:
            gc = torch.cat((y.mean(dim=(-2, -1)), self.gc_max_pool(y).flatten(1)), dim=1)
            gate = torch.sigmoid(self.gc_mlp(gc))
        else:
            gate = None
        y = y.permute(0, 2, 3, 1)
        y = self.norm(y)
        y = self.pointwise(y)
        if gate is not None:
            y = y * gate[:, None, None, :]
        y = self.layer_scale * y
        y = y.permute(0, 3, 1, 2)
        return (1.0 - self.residual_branch_scale) * residual + self.residual_branch_scale * y


class GridAttentionBlock(nn.Module):
    """Lightweight pre-LN multi-head self-attention block over 2D grid cells."""

    def __init__(
        self,
        channels: int,
        *,
        num_heads: int = 4,
        layer_scale_init: float = 1e-6,
        residual_branch_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if channels <= 0 or channels % num_heads != 0:
            raise ValueError(
                f"channels ({channels}) must be positive and divisible by num_heads ({num_heads})"
            )
        if layer_scale_init < 0.0:
            raise ValueError(f"layer_scale_init must be non-negative, got {layer_scale_init}")
        if not 0.0 < residual_branch_scale <= 1.0:
            raise ValueError(
                f"residual_branch_scale must be in (0, 1], got {residual_branch_scale}"
            )
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm = nn.LayerNorm(channels)
        self.qkv = ModularLinear(channels, channels * 3)
        self.proj = ModularLinear(channels, channels)
        self.layer_scale = nn.Parameter(torch.full((channels,), layer_scale_init))
        self.residual_branch_scale = residual_branch_scale
        mark_bounded_diagonal_parameter(
            self,
            "layer_scale",
            radius=DEFAULT_LAYER_SCALE_RADIUS,
            center=0.0,
        )

    def forward(
        self, x: Float[torch.Tensor, "batch channels H W"]
    ) -> Float[torch.Tensor, "batch channels H W"]:
        batch, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        h = self.norm(tokens)
        qkv = self.qkv(h).reshape(batch, height * width, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        out = attn.transpose(1, 2).reshape(batch, height * width, channels)
        out = self.layer_scale * self.proj(out)
        y = out.transpose(1, 2).reshape(batch, channels, height, width)
        return (1.0 - self.residual_branch_scale) * x + self.residual_branch_scale * y
