"""Model-agnostic actor EWMA state for PPO-EWMA."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn


class PolicyEWMA:
    """Maintains an unbiased exponential moving average of a policy module."""

    def __init__(self, policy: nn.Module, center_of_mass: float) -> None:
        if not math.isfinite(center_of_mass) or center_of_mass <= 0.0:
            raise ValueError(f"center_of_mass must be finite and positive, got {center_of_mass}")
        self.model = copy.deepcopy(policy).eval().requires_grad_(False)
        self.center_of_mass = float(center_of_mass)
        self.weight = 1.0
        self.age = 0.0
        self.parameters = [p.detach().float().clone() for p in policy.parameters()]

    @torch.no_grad()
    def update(self, policy: nn.Module) -> None:
        decay = self.center_of_mass / (self.center_of_mass + 1.0)
        total = 1.0 + decay * self.weight
        alpha_old = decay * self.weight / total
        alpha_new = 1.0 / total
        for average, current, destination in zip(
            self.parameters, policy.parameters(), self.model.parameters(), strict=True
        ):
            average.mul_(alpha_old).add_(current.detach().float(), alpha=alpha_new)
            destination.copy_(average)
        self.age = decay * (self.age + self.weight)
        self.weight = total

    @property
    def mean_age(self) -> float:
        return self.age / max(self.weight, 1e-12)

    def state_dict(self) -> dict[str, Any]:
        return {
            "center_of_mass": self.center_of_mass,
            "weight": self.weight,
            "age": self.age,
            "parameters": [p.detach().cpu().clone() for p in self.parameters],
        }

    @torch.no_grad()
    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if float(state["center_of_mass"]) != self.center_of_mass:
            raise ValueError(
                f"EWMA center_of_mass mismatch: saved={state['center_of_mass']}, "
                f"current={self.center_of_mass}"
            )
        self.weight = float(state["weight"])
        self.age = float(state["age"])
        saved_params = state["parameters"]
        if len(saved_params) != len(self.parameters):
            raise ValueError("EWMA parameter count mismatch")
        for average, destination, saved in zip(
            self.parameters, self.model.parameters(), saved_params, strict=True
        ):
            average.copy_(saved.to(device=average.device, dtype=torch.float32))
            destination.copy_(average)
