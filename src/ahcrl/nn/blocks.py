"""Reusable PyTorch neural network blocks."""

import torch
from jaxtyping import Float
from torch import nn
from torch.nn import functional as F

from ahcrl.nn.components import ModularRMSNorm
from ahcrl.nn.modula import (
    DEFAULT_LAYER_SCALE_RADIUS,
    ModularDepthwiseConv2d,
    ModularLinear,
    mark_bounded_diagonal_parameter,
)

__all__ = [
    "ConvNeXtBlock",
    "GridAttentionBlock",
    "MultiHeadSelfAttention",
    "SwiGLU",
    "TransformerBlock",
    "TransformerEncoder",
]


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


class MultiHeadSelfAttention(nn.Module):
    """Modula-aware, permutation-equivariant multi-head self-attention."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        if num_heads < 1 or channels % num_heads != 0:
            raise ValueError(
                f"channels ({channels}) must be positive and divisible by num_heads ({num_heads})"
            )
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.logit_scale = self.head_dim**-1.0
        self.qkv_proj = ModularLinear(channels, channels * 3, bias=False)
        self.out_proj = ModularLinear(channels, channels, bias=False)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = tensor.shape
        return tensor.reshape(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        attended = F.scaled_dot_product_attention(
            self._split_heads(q),
            self._split_heads(k),
            self._split_heads(v),
            attn_mask=attn_mask,
            scale=self.logit_scale,
        )
        merged = attended.transpose(1, 2).reshape_as(x)
        return self.out_proj(merged)


class SwiGLU(nn.Module):
    """Modula-aware SwiGLU feedforward block."""

    def __init__(self, channels: int, *, expansion: int = 2) -> None:
        super().__init__()
        hidden = channels * expansion
        self.gate_up = ModularLinear(channels, hidden * 2, bias=False)
        self.down = ModularLinear(hidden, channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class TransformerBlock(nn.Module):
    """Pre-RMSNorm SwiGLU Transformer block with Modula convex residual scaling."""

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        *,
        expansion: int = 2,
        residual_branch_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if not 0.0 < residual_branch_scale <= 1.0:
            raise ValueError(
                f"residual_branch_scale must be in (0, 1], got {residual_branch_scale}"
            )
        self.branch_scale = residual_branch_scale
        self.attn_norm = ModularRMSNorm(channels)
        self.attn = MultiHeadSelfAttention(channels, num_heads)
        self.ffn_norm = ModularRMSNorm(channels)
        self.ffn = SwiGLU(channels, expansion=expansion)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        scale = self.branch_scale
        x = (1.0 - scale) * x + scale * self.attn(self.attn_norm(x), attn_mask=attn_mask)
        x = (1.0 - scale) * x + scale * self.ffn(self.ffn_norm(x))
        return x


class TransformerEncoder(nn.Module):
    """Stack of Pre-RMSNorm SwiGLU Transformer blocks."""

    def __init__(
        self,
        channels: int,
        blocks: int,
        num_heads: int = 4,
        *,
        expansion: int = 2,
    ) -> None:
        super().__init__()
        if blocks < 1:
            raise ValueError(f"blocks must be positive, got {blocks}")
        branch_scale = 1.0 / (2 * blocks)
        self.blocks = nn.ModuleList(
            TransformerBlock(
                channels,
                num_heads=num_heads,
                expansion=expansion,
                residual_branch_scale=branch_scale,
            )
            for _ in range(blocks)
        )
        self.final_norm = ModularRMSNorm(channels)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, attn_mask=attn_mask)
        return self.final_norm(x)
