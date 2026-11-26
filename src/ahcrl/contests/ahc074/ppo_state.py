"""Serializable reward scale and actor-only PPO-EWMA state."""

from __future__ import annotations

import copy
from typing import Any

import torch

from .model import Policy


class RewardScaler:
    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def scale(self, rewards: torch.Tensor) -> torch.Tensor:
        count = rewards.numel()
        mean = float(rewards.mean())
        m2 = float((rewards - mean).square().sum())
        total = self.count + count
        delta = mean - self.mean
        self.m2 += m2 + delta * delta * self.count * count / total
        self.mean += delta * count / total
        self.count = total
        return rewards / max((self.m2 / self.count) ** 0.5, 1.0)

    def state_dict(self) -> dict[str, Any]:
        return dict(count=self.count, mean=self.mean, m2=self.m2)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.count, self.mean, self.m2 = (
            int(state["count"]),
            float(state["mean"]),
            float(state["m2"]),
        )


class PolicyEWMA:
    def __init__(self, policy: Policy, center_of_mass: float) -> None:
        self.model = copy.deepcopy(policy).eval().requires_grad_(False)
        self.center_of_mass = center_of_mass
        self.weight = 1.0
        self.age = 0.0
        self.parameters = [p.detach().float().clone() for p in policy.parameters()]

    @torch.no_grad()
    def update(self, policy: Policy) -> None:
        decay = self.center_of_mass / (self.center_of_mass + 1.0)
        total = 1 + decay * self.weight
        for average, current, destination in zip(
            self.parameters, policy.parameters(), self.model.parameters(), strict=True
        ):
            average.mul_(decay * self.weight / total).add_(current.float(), alpha=1 / total)
            destination.copy_(average)
        self.age = decay * (self.age + self.weight)
        self.weight = total

    def state_dict(self) -> dict[str, Any]:
        return dict(
            center_of_mass=self.center_of_mass,
            weight=self.weight,
            age=self.age,
            parameters=[p.cpu().clone() for p in self.parameters],
        )

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["center_of_mass"] != self.center_of_mass:
            raise ValueError("EWMA center of mass mismatch")
        self.weight, self.age = float(state["weight"]), float(state["age"])
        for average, destination, saved in zip(
            self.parameters, self.model.parameters(), state["parameters"], strict=True
        ):
            average.copy_(saved)
            destination.copy_(average)
