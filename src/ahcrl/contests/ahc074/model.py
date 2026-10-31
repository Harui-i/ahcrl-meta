"""Shared NNUE actor for BC/PPO and a fully independent NNUE critic."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.distributions import Categorical

from ahcrl.nn.modula import ModularEmbedding, ModularLinear, ModularReadoutLinear

from .encoder import ACTIVE_FEATURES, FEATURE_COUNT, encode_observation
from .nnue_ops import embedding_sum

ARCHITECTURE = "nnue_v1"


class SparseTower(nn.Module):
    def __init__(self, accumulator_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.embedding = ModularEmbedding(FEATURE_COUNT, accumulator_dim)
        self.projection = ModularLinear(accumulator_dim, hidden_dim)
        self.scale = 1 / math.sqrt(ACTIVE_FEATURES)

    def accumulate(self, indices: torch.Tensor) -> torch.Tensor:
        return embedding_sum(self.embedding.weight, indices)

    def hidden(self, accumulator: torch.Tensor) -> torch.Tensor:
        return self.projection((accumulator * self.scale).clamp(0, 1)).relu()

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return self.hidden(self.accumulate(indices))


def select_actions(
    logits: torch.Tensor, temperature: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    if temperature == 0:
        actions = logits.argmax(-1)
        logprob = logits.log_softmax(-1).gather(-1, actions[:, None]).squeeze(-1)
        return actions, logprob
    scaled = logits / temperature
    noise = -torch.empty_like(scaled).exponential_().log()
    actions = (scaled + noise).argmax(-1)
    logprob = scaled.log_softmax(-1).gather(-1, actions[:, None]).squeeze(-1)
    return actions, logprob


class Policy(nn.Module):
    def __init__(self, accumulator_dim: int = 256, hidden_dim: int = 32) -> None:
        super().__init__()
        self.tower = SparseTower(accumulator_dim, hidden_dim)
        self.moves = ModularReadoutLinear(hidden_dim, 144)
        self.finish = ModularReadoutLinear(hidden_dim + 4, 1)

    def logits_from_cache(
        self,
        hidden: torch.Tensor,
        moves: torch.Tensor,
        legal: torch.Tensor,
        global_features: torch.Tensor,
    ) -> torch.Tensor:
        moves = moves.masked_fill(~legal, -torch.inf).flatten(1)
        finish = self.finish(torch.cat((hidden.mean(1), global_features), -1))
        return torch.cat((moves, finish), -1)

    def forward(self, papers, order, target, global_features) -> torch.Tensor:
        indices, legal = encode_observation(papers, order, target)
        hidden = self.tower(indices)
        return self.logits_from_cache(hidden, self.moves(hidden), legal, global_features)

    def sample(self, papers, order, target, global_features, temperature: float = 1.0):
        return select_actions(self(papers, order, target, global_features), temperature)

    def evaluate_actions(self, papers, order, target, global_features, actions):
        distribution = Categorical(
            logits=self(papers, order, target, global_features), validate_args=False
        )
        return distribution.log_prob(actions), distribution.entropy()


class Critic(nn.Module):
    def __init__(self, accumulator_dim: int = 256, hidden_dim: int = 32) -> None:
        super().__init__()
        self.tower = SparseTower(accumulator_dim, hidden_dim)
        self.value = ModularReadoutLinear(hidden_dim + 4, 1)

    def value_from_cache(self, hidden: torch.Tensor, global_features: torch.Tensor) -> torch.Tensor:
        return self.value(torch.cat((hidden.mean(1), global_features), -1)).squeeze(-1)

    def forward(self, papers, order, target, global_features) -> torch.Tensor:
        indices, _ = encode_observation(papers, order, target)
        return self.value_from_cache(self.tower(indices), global_features)


class PPOModel(nn.Module):
    def __init__(self, accumulator_dim: int = 256, hidden_dim: int = 32) -> None:
        super().__init__()
        if min(accumulator_dim, hidden_dim) < 1:
            raise ValueError("accumulator_dim and hidden_dim must be positive")
        self.policy = Policy(accumulator_dim, hidden_dim)
        self.critic = Critic(accumulator_dim, hidden_dim)


def validate_checkpoint(payload: dict[str, Any]) -> None:
    if payload.get("config", {}).get("model_architecture") != ARCHITECTURE:
        raise ValueError(
            "AHC074 requires an nnue_v1 checkpoint; old MLP checkpoints cannot be loaded"
        )
