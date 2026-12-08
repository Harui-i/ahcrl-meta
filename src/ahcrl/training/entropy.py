"""Normalized policy entropy and target-entropy dual controller."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch

ENTROPY_CONFIG_DEFAULTS: dict[str, Any] = {
    "normalized_entropy": False,
    "entropy_target_start": None,
    "entropy_target_end": None,
    "entropy_target_schedule": "linear",
    "entropy_auto_lr": 0.3,
    "entropy_coef_min": 1e-6,
    "entropy_coef_max": 0.1,
}

ENTROPY_FLOAT_OPTIONAL_KEYS: frozenset[str] = frozenset(
    {"entropy_target_start", "entropy_target_end"}
)

ENTROPY_RESUME_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "entropy_target_start",
        "entropy_target_end",
        "entropy_target_schedule",
        "entropy_auto_lr",
    }
)

VALID_ENTROPY_TARGET_SCHEDULES: frozenset[str] = frozenset({"linear", "neg_sin"})


def normalized_entropy(entropy: torch.Tensor, legal_counts: torch.Tensor) -> torch.Tensor:
    """Normalize per-sample entropy by ``log(legal_counts)`` for states with >= 2 legal actions.

    States with fewer than 2 legal actions have zero maximum entropy and return 0.
    """
    if entropy.shape != legal_counts.shape:
        raise ValueError(
            f"entropy shape {tuple(entropy.shape)} must match legal_counts shape "
            f"{tuple(legal_counts.shape)}"
        )
    valid = legal_counts >= 2
    denom = legal_counts.clamp(min=2).to(dtype=entropy.dtype).log()
    return torch.where(valid, entropy / denom, torch.zeros_like(entropy))


def mean_normalized_entropy(entropy: torch.Tensor, legal_counts: torch.Tensor) -> torch.Tensor:
    """Return the differentiable mean of normalized entropy over states with >= 2 legal actions."""
    per_sample = normalized_entropy(entropy, legal_counts)
    valid = legal_counts >= 2
    valid_count = valid.sum()
    if int(valid_count.item()) == 0:
        return per_sample.sum() * 0.0
    return per_sample.sum() / valid_count.to(dtype=per_sample.dtype)


def masked_normalized_entropy(entropy: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute mean normalized entropy from a boolean action mask."""
    legal_counts = mask.to(dtype=torch.int64).sum(dim=-1)
    return mean_normalized_entropy(entropy, legal_counts)


class NormalizedEntropyAccumulator:
    """Accumulates valid-state-weighted normalized entropy across PPO minibatches."""

    def __init__(self) -> None:
        self._weighted_sum: torch.Tensor | None = None
        self._valid_count: torch.Tensor | None = None

    def add(self, entropy: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return differentiable minibatch mean and accumulate exact valid-state totals."""
        legal_counts = mask.to(dtype=torch.int64).sum(dim=-1)
        per_sample = normalized_entropy(entropy, legal_counts)
        valid_count = (legal_counts >= 2).sum()
        valid_sum = per_sample.sum()
        if self._weighted_sum is None:
            self._weighted_sum = valid_sum.detach().to(dtype=torch.float64)
            self._valid_count = valid_count.detach().to(dtype=torch.int64)
        else:
            assert self._valid_count is not None
            self._weighted_sum = self._weighted_sum + valid_sum.detach().to(dtype=torch.float64)
            self._valid_count = self._valid_count + valid_count.detach().to(dtype=torch.int64)
        denom = valid_count.clamp(min=1).to(dtype=per_sample.dtype)
        return valid_sum / denom

    @property
    def weighted_sum(self) -> float:
        if self._weighted_sum is None:
            return 0.0
        return float(self._weighted_sum.item())

    @property
    def valid_count(self) -> int:
        if self._valid_count is None:
            return 0
        return int(self._valid_count.item())

    @property
    def mean(self) -> float | None:
        count = self.valid_count
        if count == 0:
            return None
        return self.weighted_sum / count

    def stats(self) -> dict[str, float]:
        if self._weighted_sum is None or self._valid_count is None:
            return {
                "normalized_entropy": 0.0,
                "normalized_entropy_valid_count": 0.0,
            }
        weighted_sum_value, valid_count_value = torch.stack(
            (self._weighted_sum, self._valid_count.to(dtype=torch.float64))
        ).tolist()
        return {
            "normalized_entropy": (
                0.0 if valid_count_value <= 0.0 else weighted_sum_value / valid_count_value
            ),
            "normalized_entropy_valid_count": valid_count_value,
        }


class AdaptiveEntropyController:
    """Dual log-space controller that adapts ``entropy_coef`` toward a normalized entropy target.

    Updates ``log(coef) <- clamp(log(coef) + lr * (target(progress) - observed), log_min, log_max)``
    after each PPO update so ``entropy_coef`` automatically adapts across contests with different
    action-space sizes, reward scales, and optimizer gradient geometries (e.g. Modula).
    """

    def __init__(
        self,
        *,
        initial_coef: float,
        target_start: float,
        target_end: float | None = None,
        target_schedule: str = "linear",
        lr: float = 0.3,
        min_coef: float = 1e-6,
        max_coef: float = 0.1,
        max_log_step: float = 0.5,
    ) -> None:
        if not math.isfinite(initial_coef) or initial_coef <= 0.0:
            raise ValueError("initial_coef must be finite and positive")
        if not math.isfinite(min_coef) or min_coef <= 0.0:
            raise ValueError("min_coef must be finite and positive")
        if not math.isfinite(max_coef) or max_coef < min_coef:
            raise ValueError("max_coef must be finite and >= min_coef")
        if not 0.0 < target_start < 1.0:
            raise ValueError("target_start must be in (0, 1)")
        resolved_end = target_start if target_end is None else target_end
        if not 0.0 < resolved_end < 1.0:
            raise ValueError("target_end must be in (0, 1)")
        if target_schedule not in VALID_ENTROPY_TARGET_SCHEDULES:
            raise ValueError(
                f"target_schedule must be one of {sorted(VALID_ENTROPY_TARGET_SCHEDULES)}, "
                f"got {target_schedule!r}"
            )
        if not math.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be finite and positive")
        if not math.isfinite(max_log_step) or max_log_step <= 0.0:
            raise ValueError("max_log_step must be finite and positive")

        self.target_start = float(target_start)
        self.target_end = float(resolved_end)
        self.target_schedule = str(target_schedule)
        self.lr = float(lr)
        self.min_coef = float(min_coef)
        self.max_coef = float(max_coef)
        self.max_log_step = float(max_log_step)
        self.log_min = math.log(self.min_coef)
        self.log_max = math.log(self.max_coef)
        clamped_init = min(max(float(initial_coef), self.min_coef), self.max_coef)
        self.log_coef = math.log(clamped_init)

    @property
    def coef(self) -> float:
        return math.exp(self.log_coef)

    def target_at(self, progress: float) -> float:
        clamped = min(max(float(progress), 0.0), 1.0)
        if self.target_schedule == "neg_sin":
            fraction = math.sin(0.5 * math.pi * clamped)
        else:
            fraction = clamped
        return self.target_start + (self.target_end - self.target_start) * fraction

    def update(self, observed_normalized_entropy: float, *, progress: float) -> dict[str, float]:
        if not math.isfinite(observed_normalized_entropy):
            raise ValueError("observed_normalized_entropy must be finite")
        target = self.target_at(progress)
        error = target - float(observed_normalized_entropy)
        delta = min(max(self.lr * error, -self.max_log_step), self.max_log_step)
        self.log_coef = min(max(self.log_coef + delta, self.log_min), self.log_max)
        return {
            "entropy_coef": self.coef,
            "target_normalized_entropy": target,
            "normalized_entropy_error": error,
        }

    def state_dict(self) -> dict[str, float | str]:
        return {
            "log_coef": self.log_coef,
            "target_start": self.target_start,
            "target_end": self.target_end,
            "target_schedule": self.target_schedule,
            "lr": self.lr,
            "min_coef": self.min_coef,
            "max_coef": self.max_coef,
            "max_log_step": self.max_log_step,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.log_coef = min(max(float(state["log_coef"]), self.log_min), self.log_max)


def build_entropy_controller(config: Mapping[str, Any]) -> AdaptiveEntropyController | None:
    """Validate entropy config fields and build an ``AdaptiveEntropyController`` if enabled."""
    target_start = config.get("entropy_target_start")
    target_end = config.get("entropy_target_end")
    target_schedule = str(
        config.get("entropy_target_schedule", ENTROPY_CONFIG_DEFAULTS["entropy_target_schedule"])
    )
    if target_schedule not in VALID_ENTROPY_TARGET_SCHEDULES:
        raise ValueError(
            f"entropy_target_schedule must be one of {sorted(VALID_ENTROPY_TARGET_SCHEDULES)}, "
            f"got {target_schedule!r}"
        )
    if target_start is None:
        if target_end is not None:
            raise ValueError("entropy_target_end requires entropy_target_start")
        return None
    return AdaptiveEntropyController(
        initial_coef=float(config["entropy_coef"]),
        target_start=float(target_start),
        target_end=None if target_end is None else float(target_end),
        target_schedule=target_schedule,
        lr=float(config.get("entropy_auto_lr", ENTROPY_CONFIG_DEFAULTS["entropy_auto_lr"])),
        min_coef=float(config.get("entropy_coef_min", ENTROPY_CONFIG_DEFAULTS["entropy_coef_min"])),
        max_coef=float(config.get("entropy_coef_max", ENTROPY_CONFIG_DEFAULTS["entropy_coef_max"])),
    )


def entropy_metrics(
    stats: Mapping[str, float],
    *,
    entropy_coef: float,
    entropy_update: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Build standardized W&B entropy metrics for PPO trainers."""
    result: dict[str, float] = {
        "train/entropy_coef": float(entropy_coef),
    }
    if "normalized_entropy" in stats and stats.get("normalized_entropy_valid_count", 1.0) > 0.0:
        result["train/normalized_entropy"] = float(stats["normalized_entropy"])
    if entropy_update is not None:
        result["train/target_normalized_entropy"] = float(
            entropy_update["target_normalized_entropy"]
        )
        result["train/next_entropy_coef"] = float(entropy_update["entropy_coef"])
    return result
