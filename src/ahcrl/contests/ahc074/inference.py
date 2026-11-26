"""Stateful exact-function NNUE inference for rollout/evaluation.

The cache is parameter dependent: weight updates, resets and shape changes are
handled automatically. Training always uses a fresh differentiable full sum.
"""

from __future__ import annotations

import torch

from .encoder import (
    ACTIVE_FEATURES,
    TARGET_FEATURE_INDEX,
    encode_active_observation,
    encode_observation,
)
from .model import Critic, Policy, SparseTower, select_actions
from .nnue_ops import update_gpu_cache


class TowerCache:
    def __init__(self, tower: SparseTower, readout=None) -> None:
        self.tower = tower
        self.readout = readout
        self.previous: torch.Tensor | None = None
        self.version: tuple[tuple[int, int], ...] = ()
        self.accumulator = torch.empty(0)
        self.hidden = torch.empty(0)
        self.outputs = torch.empty(0)

    def reset(self) -> None:
        self.previous = None

    @torch.no_grad()
    def update(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        parameters = list(self.tower.parameters())
        if self.readout is not None:
            parameters.extend(self.readout.parameters())
        version = tuple((p._version, p.data_ptr()) for p in parameters)
        reset = (
            self.previous is None
            or self.previous.shape != ids.shape
            or self.previous.device != ids.device
            or self.version != version
        )
        if reset:
            self.previous = torch.zeros_like(ids)
            shape = (*ids.shape[:-1], self.tower.embedding.embedding_dim)
            self.accumulator = torch.empty(shape, device=ids.device)
            self.hidden = torch.empty(
                (*ids.shape[:-1], self.tower.projection.out_features), device=ids.device
            )
            self.outputs = torch.empty(
                (*ids.shape[:-1], 0 if self.readout is None else self.readout.out_features),
                device=ids.device,
            )
        assert self.previous is not None
        self.version = version
        if ids.is_cuda:
            update_gpu_cache(
                self.tower,
                self.readout,
                ids,
                self.previous,
                self.accumulator,
                self.hidden,
                self.outputs,
                reset,
            )
        else:
            self._cpu_update(ids, reset)
        return self.hidden, self.outputs

    def _cpu_update(self, ids: torch.Tensor, reset: bool) -> None:
        assert self.previous is not None
        current = ids.reshape(-1, ACTIVE_FEATURES)
        previous = self.previous.reshape_as(current)
        raw = self.accumulator.flatten(0, 1)
        hidden = self.hidden.flatten(0, 1)
        output = self.outputs.flatten(0, 1)
        dirty = (
            torch.ones(current.shape[0], dtype=torch.bool)
            if reset
            else (current != previous).any(-1)
        )
        rows = dirty.nonzero().flatten()
        if not len(rows):
            return
        refresh = (
            torch.ones(len(rows), dtype=torch.bool)
            if reset
            else current[rows, TARGET_FEATURE_INDEX] != previous[rows, TARGET_FEATURE_INDEX]
        )
        full_rows = rows[refresh]
        if len(full_rows):
            raw[full_rows] = self.tower.accumulate(current[full_rows])
        delta_rows = rows[~refresh]
        if len(delta_rows):
            before, after = previous[delta_rows], current[delta_rows]
            equal = before[:, :, None] == after[:, None, :]
            removed, added = ~equal.any(-1), ~equal.any(-2)
            delta = torch.zeros_like(raw[delta_rows])
            delta.index_add_(0, removed.nonzero()[:, 0], -self.tower.embedding(before[removed]))
            delta.index_add_(0, added.nonzero()[:, 0], self.tower.embedding(after[added]))
            raw[delta_rows] += delta
        hidden[rows] = self.tower.hidden(raw[rows])
        if self.readout is not None:
            output[rows] = self.readout(hidden[rows])
        previous[rows] = current[rows]


class NNUEInference:
    """Actor and optional independent critic with common feature construction."""

    def __init__(
        self, policy: Policy, critic: Critic | None = None, *, compile: bool = False
    ) -> None:
        self.policy = policy
        self.critic = critic
        self.actor = TowerCache(policy.tower, policy.moves)
        self.value = None if critic is None else TowerCache(critic.tower)
        self.select = torch.compile(select_actions, dynamic=False) if compile else select_actions
        self.encode = (
            torch.compile(encode_active_observation, dynamic=False)
            if compile
            else encode_active_observation
        )
        self.finish_logits = (
            torch.compile(policy.logits_from_cache, dynamic=False)
            if compile
            else policy.logits_from_cache
        )
        self.value_readout = (
            torch.compile(critic.value_from_cache, dynamic=False)
            if compile and critic is not None
            else None
            if critic is None
            else critic.value_from_cache
        )

    def reset(self) -> None:
        self.actor.reset()
        if self.value is not None:
            self.value.reset()

    @torch.no_grad()
    def forward(self, order, target, global_features, group):
        ids, legal = self.encode(order, target, group)
        hidden, moves = self.actor.update(ids)
        logits = self.finish_logits(hidden, moves, legal, global_features)
        values = None
        if self.value is not None:
            assert self.value_readout is not None
            value_ids, _ = encode_observation(order, target)
            hidden, _ = self.value.update(value_ids)
            values = self.value_readout(hidden, global_features, group)
        return logits, values

    @torch.no_grad()
    def sample(self, order, target, global_features, group, temperature: float = 1.0):
        logits, values = self.forward(order, target, global_features, group)
        action, logprob = self.select(logits, temperature)
        return action, logprob, values
