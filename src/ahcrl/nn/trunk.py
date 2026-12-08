"""Shared ConvNeXt trunk construction for contest models."""

from torch import nn

from ahcrl.nn.blocks import ConvNeXtBlock, GridAttentionBlock
from ahcrl.nn.components import make_group_norm
from ahcrl.nn.modula import ModularConv2d


def make_trunk(
    *,
    in_channels: int,
    channels: int,
    blocks: int,
    kernel_size: int = 3,
    global_context: bool = False,
    grid_attention: bool = False,
) -> nn.Sequential:
    """Build the shared ConvNeXt spatial feature trunk used by contest models."""
    total_residual_blocks = blocks + (1 if grid_attention else 0)
    layers: list[nn.Module] = [
        ModularConv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
        make_group_norm(channels),
        nn.ReLU(inplace=True),
        *[
            ConvNeXtBlock(
                channels,
                kernel_size=kernel_size,
                residual_branch_scale=1.0 / total_residual_blocks,
                global_context=global_context,
            )
            for _ in range(blocks)
        ],
    ]
    if grid_attention:
        layers.append(
            GridAttentionBlock(
                channels,
                num_heads=4,
                residual_branch_scale=1.0 / total_residual_blocks,
            )
        )
    return nn.Sequential(*layers)
