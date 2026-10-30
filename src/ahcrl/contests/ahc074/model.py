"""Small dot-product policy and fully independent critic for AHC074."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Categorical

from ahcrl.nn.modula import ModularLinear, ModularReadoutLinear

from .encoder import MOVE_FEATURES, PAPER_FEATURES, K, move_features, paper_features


def mlp(inputs: int, width: int, layers: int) -> nn.Sequential:
    modules: list[nn.Module] = []
    for _ in range(layers):
        modules.extend((ModularLinear(inputs, width), nn.ReLU()))
        inputs = width
    return nn.Sequential(*modules)


class Policy(nn.Module):
    def __init__(self, width: int = 32, layers: int = 2, dot_dim: int = 16) -> None:
        super().__init__()
        self.encoder = mlp(PAPER_FEATURES, width, layers)
        self.paper_key = ModularReadoutLinear(width, dot_dim)
        self.paper_query = ModularReadoutLinear(width + 4, dot_dim)
        self.finish = ModularReadoutLinear(width + 4, 1)
        self.move_encoder = mlp(MOVE_FEATURES, width, layers)
        self.move_key = ModularReadoutLinear(width, dot_dim)
        self.move_query = ModularReadoutLinear(2 * width + 4, dot_dim)
        self.scale = math.sqrt(dot_dim)

    def context(
        self,
        plates: torch.Tensor,
        positions: torch.Tensor,
        target: torch.Tensor,
        global_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features, legal = paper_features(plates, positions, target)
        encoded = self.encoder(features)
        context = torch.cat((encoded.mean(1), global_features), -1)
        logits = (self.paper_key(encoded) * self.paper_query(context)[:, None]).sum(-1) / self.scale
        logits = logits.masked_fill(~legal, -torch.inf)
        return torch.cat((logits, self.finish(context)), -1), encoded, context

    def conditional(
        self,
        plates: torch.Tensor,
        positions: torch.Tensor,
        target: torch.Tensor,
        paper: torch.Tensor,
        encoded: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        batch = torch.arange(plates.shape[0], device=plates.device)
        selected = encoded[batch, paper.clamp_max(K - 1)]
        query = self.move_query(torch.cat((context, selected), -1))
        keys = self.move_key(self.move_encoder(move_features(plates, positions, target, paper)))
        return (keys * query[:, None]).sum(-1) / self.scale

    def forward(
        self,
        plates: torch.Tensor,
        positions: torch.Tensor,
        target: torch.Tensor,
        global_features: torch.Tensor,
        paper: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, encoded, context = self.context(plates, positions, target, global_features)
        return logits, self.conditional(plates, positions, target, paper, encoded, context)

    def sample(
        self,
        plates: torch.Tensor,
        positions: torch.Tensor,
        target: torch.Tensor,
        global_features: torch.Tensor,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, encoded, context = self.context(plates, positions, target, global_features)
        source = Categorical(logits=logits / max(temperature, 1e-8))
        paper = logits.argmax(-1) if temperature == 0 else source.sample()
        move_logits = self.conditional(plates, positions, target, paper, encoded, context)
        move = Categorical(logits=move_logits / max(temperature, 1e-8))
        depth = move_logits.argmax(-1) if temperature == 0 else move.sample()
        action = torch.where(paper == K, K * K, paper * K + depth)
        logprob = source.log_prob(paper) + torch.where(paper == K, 0.0, move.log_prob(depth))
        return action, logprob

    def evaluate_actions(
        self,
        plates: torch.Tensor,
        positions: torch.Tensor,
        target: torch.Tensor,
        global_features: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        paper, depth = actions // K, actions % K
        logits, move_logits = self(plates, positions, target, global_features, paper)
        source, move = Categorical(logits=logits), Categorical(logits=move_logits)
        logprob = source.log_prob(paper) + torch.where(paper == K, 0.0, move.log_prob(depth))
        # Unbiased conditional-entropy estimator for sampled source actions.
        entropy = source.entropy() + torch.where(paper == K, 0.0, move.entropy())
        return logprob, entropy


class Critic(nn.Module):
    def __init__(self, width: int = 32, layers: int = 2) -> None:
        super().__init__()
        self.encoder = mlp(PAPER_FEATURES, width, layers)
        self.head = nn.Sequential(
            ModularLinear(width * 2 + 4, width),
            nn.ReLU(),
            ModularReadoutLinear(width, 1),
        )

    def forward(
        self,
        plates: torch.Tensor,
        positions: torch.Tensor,
        target: torch.Tensor,
        global_features: torch.Tensor,
    ) -> torch.Tensor:
        features, _ = paper_features(plates, positions, target)
        encoded = self.encoder(features)
        maximum = encoded.float().amax(1).to(encoded.dtype)
        return self.head(torch.cat((encoded.mean(1), maximum, global_features), -1)).squeeze(-1)


class PPOModel(nn.Module):
    def __init__(self, width: int = 32, layers: int = 2, dot_dim: int = 16) -> None:
        super().__init__()
        if min(width, layers, dot_dim) < 1:
            raise ValueError("width, layers and dot_dim must be positive")
        self.policy = Policy(width, layers, dot_dim)
        self.critic = Critic(width, layers)
