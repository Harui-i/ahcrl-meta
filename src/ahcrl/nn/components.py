"""Reusable PyTorch neural network components."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from ahcrl.nn.modula import DEFAULT_NORM_GAIN_RADIUS, mark_bounded_diagonal_parameter

__all__ = [
    "Coord2dConcat",
    "GlobalMeanMaxPool",
    "ModularRMSNorm",
    "make_group_norm",
    "safe_amax",
]


def make_group_norm(channels: int, *, max_groups: int = 8) -> nn.GroupNorm:
    if channels <= 0:
        raise ValueError(f"channels must be positive, got {channels}")
    if max_groups <= 0:
        raise ValueError(f"max_groups must be positive, got {max_groups}")

    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)

    raise AssertionError("unreachable")


def safe_amax(
    x: torch.Tensor, dim: int | tuple[int, ...], *, keepdim: bool = False
) -> torch.Tensor:
    """Compute amax in FP32 to avoid torch.compile BF16/FP16 backward NaNs."""
    return x.float().amax(dim=dim, keepdim=keepdim).to(dtype=x.dtype)


class ModularRMSNorm(nn.Module):
    """Pure-ATen RMSNorm compatible with Modula and all LibTorch/TorchScript versions."""

    def __init__(self, channels: int, *, eps: float = 1e-6) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")
        self.channels = channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        mark_bounded_diagonal_parameter(
            self,
            "weight",
            radius=DEFAULT_NORM_GAIN_RADIUS,
            center=1.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(dtype=x.dtype) * self.weight


class Coord2dConcat(nn.Module):
    """Concatenate normalized [-1, 1] (row, col) coordinate channels to an NCHW tensor."""

    def __init__(self, height: int, width: int) -> None:
        super().__init__()
        if height <= 0 or width <= 0:
            raise ValueError(f"height and width must be positive, got ({height}, {width})")
        ys = torch.linspace(-1.0, 1.0, height) if height > 1 else torch.zeros(1)
        xs = torch.linspace(-1.0, 1.0, width) if width > 1 else torch.zeros(1)
        row, col = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coords", torch.stack((row, col), dim=0).unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coords = cast(torch.Tensor, self.coords).to(dtype=x.dtype, device=x.device)
        return torch.cat((x, coords.expand(x.shape[0], -1, -1, -1)), dim=1)


class GlobalMeanMaxPool(nn.Module):
    """BF16-safe global mean + max pooling for NCHW tensors -> [B, 2*C]."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(-2, -1))
        maximum = safe_amax(x, dim=(-2, -1))
        return torch.cat((mean, maximum), dim=1)
