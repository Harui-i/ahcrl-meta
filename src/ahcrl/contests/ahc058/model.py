"""AHC058 PPO policy/value networks: 11-token Pre-RMSNorm SwiGLU Transformer."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ahcrl.contests.ahc058.encoder import (
    FEATURES_PER_MACHINE,
    GLOBAL_FEATURES,
    LEVELS,
    MACHINES,
)
from ahcrl.nn.modula import ModularLinear, ModularReadoutLinear

MACHINE_FEATURE_DIM = LEVELS * FEATURES_PER_MACHINE
MACHINE_FLAT_DIM = MACHINES * MACHINE_FEATURE_DIM


class _SelfAttention(nn.Module):
    """Modula-aware, permutation-equivariant multi-head self-attention (no PosEnc)."""

    def __init__(self, channels: int, heads: int) -> None:
        super().__init__()
        if heads < 1 or channels % heads != 0:
            raise ValueError(f"heads ({heads}) must be positive and divide channels ({channels})")
        self.heads = heads
        self.head_dim = channels // heads
        self.logit_scale = self.head_dim**-1.0
        self.qkv_proj = ModularLinear(channels, channels * 3, bias=False)
        self.out_proj = ModularLinear(channels, channels, bias=False)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = tensor.shape
        return tensor.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        attended = F.scaled_dot_product_attention(
            self._split_heads(q),
            self._split_heads(k),
            self._split_heads(v),
            scale=self.logit_scale,
        )
        merged = attended.transpose(1, 2).reshape_as(x)
        return self.out_proj(merged)


class _SwiGLU(nn.Module):
    """SwiGLU feedforward block with 2x hidden dimension."""

    def __init__(self, channels: int, expansion: int = 2) -> None:
        super().__init__()
        hidden = channels * expansion
        self.gate_up = ModularLinear(channels, hidden * 2, bias=False)
        self.down = ModularLinear(hidden, channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class _TransformerBlock(nn.Module):
    def __init__(self, channels: int, heads: int, branch_scale: float) -> None:
        super().__init__()
        self.branch_scale = branch_scale
        self.attn_norm = nn.RMSNorm(channels)
        self.attn = _SelfAttention(channels, heads)
        self.ffn_norm = nn.RMSNorm(channels)
        self.ffn = _SwiGLU(channels, expansion=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.branch_scale
        x = (1.0 - scale) * x + scale * self.attn(self.attn_norm(x))
        x = (1.0 - scale) * x + scale * self.ffn(self.ffn_norm(x))
        return x


class _TransformerTrunk(nn.Module):
    """Encodes AHC058 observation into 10 machine tokens + 1 global token (11 tokens)."""

    def __init__(self, channels: int, blocks: int, heads: int) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")
        if blocks < 1:
            raise ValueError(f"blocks must be positive, got {blocks}")
        self.machine_embed = ModularLinear(MACHINE_FEATURE_DIM, channels)
        self.global_embed = ModularLinear(GLOBAL_FEATURES, channels)
        branch_scale = 1.0 / (2 * blocks)
        self.blocks = nn.ModuleList(
            _TransformerBlock(channels, heads, branch_scale) for _ in range(blocks)
        )
        self.final_norm = nn.RMSNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        machines = (
            x[:, :MACHINE_FLAT_DIM]
            .reshape(batch, LEVELS, MACHINES, FEATURES_PER_MACHINE)
            .transpose(1, 2)
            .reshape(batch, MACHINES, MACHINE_FEATURE_DIM)
        )
        global_feat = x[:, MACHINE_FLAT_DIM:].unsqueeze(1)
        tokens = torch.cat((self.machine_embed(machines), self.global_embed(global_feat)), dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return self.final_norm(tokens)


class _PolicyTransformer(nn.Module):
    def __init__(self, channels: int, blocks: int, heads: int) -> None:
        super().__init__()
        self.trunk = _TransformerTrunk(channels, blocks, heads)
        self.machine_head = ModularReadoutLinear(channels, LEVELS, bias=False)
        self.noop_head = ModularReadoutLinear(channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.trunk(x)
        machine_logits = (
            self.machine_head(tokens[:, :MACHINES])
            .transpose(1, 2)
            .reshape(x.shape[0], LEVELS * MACHINES)
        )
        noop_logit = self.noop_head(tokens[:, MACHINES])
        return torch.cat((machine_logits, noop_logit), dim=-1)


class _ValueTransformer(nn.Module):
    def __init__(self, channels: int, blocks: int, heads: int) -> None:
        super().__init__()
        self.trunk = _TransformerTrunk(channels, blocks, heads)
        self.head = ModularReadoutLinear(channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.trunk(x)
        return self.head(tokens[:, MACHINES])


class PPOModel(nn.Module):
    def __init__(self, channels: int = 128, blocks: int = 2, heads: int = 4) -> None:
        super().__init__()
        self.policy = _PolicyTransformer(channels, blocks, heads)
        self.value = _ValueTransformer(channels, blocks, heads)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.policy(x), self.value(x).squeeze(-1)

    def policy_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.policy(x)

    def value_predictions(self, x: torch.Tensor) -> torch.Tensor:
        return self.value(x).squeeze(-1)
