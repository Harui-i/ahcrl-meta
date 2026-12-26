"""Shared numerically guarded PPO policy-ratio calculations."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PolicySurrogateResult:
    loss: torch.Tensor | None
    clipping_ratio: torch.Tensor | None
    current_behavior_log_ratio: torch.Tensor
    current_behavior_ratio: torch.Tensor | None
    proximal_behavior_ratio: torch.Tensor | None
    current_behavior_approx_kl: torch.Tensor | None
    max_abs_log_ratio: torch.Tensor
    stop_reason: str | None


def tensor_range(tensor: torch.Tensor) -> str:
    """Return a compact range including the number of non-finite values."""

    finite = tensor[torch.isfinite(tensor)]
    if finite.numel() == 0:
        return f"no finite values nonfinite_count={tensor.numel()}"
    nonfinite_count = tensor.numel() - finite.numel()
    return (
        f"finite_min={finite.min().item():.6g} finite_max={finite.max().item():.6g} "
        f"nonfinite_count={nonfinite_count}"
    )


def policy_surrogate(
    *,
    new_logprob: torch.Tensor,
    behavior_logprob: torch.Tensor,
    advantages: torch.Tensor,
    clip: float,
    proximal_logprob: torch.Tensor | None = None,
    max_abs_log_ratio: float | None = None,
    target_kl: float | None = None,
) -> PolicySurrogateResult:
    """Return a PPO surrogate, or a trust-region stop before unsafe exponentiation."""

    if max_abs_log_ratio is not None and max_abs_log_ratio <= 0.0:
        raise ValueError("max_abs_log_ratio must be positive")
    if target_kl is not None and target_kl <= 0.0:
        raise ValueError("target_kl must be positive")

    current_behavior_log_ratio = new_logprob - behavior_logprob
    log_ratios = [current_behavior_log_ratio]
    current_proximal_log_ratio = None
    proximal_behavior_log_ratio = None
    if proximal_logprob is not None:
        current_proximal_log_ratio = new_logprob - proximal_logprob
        proximal_behavior_log_ratio = proximal_logprob - behavior_logprob
        log_ratios.extend((current_proximal_log_ratio, proximal_behavior_log_ratio))
    ratio_finite_checks = [torch.isfinite(log_ratio).all() for log_ratio in log_ratios]
    observed_max_abs = torch.stack([log_ratio.abs().max() for log_ratio in log_ratios]).max()
    if max_abs_log_ratio is not None:
        pre_exp_values = torch.stack([*ratio_finite_checks, observed_max_abs]).cpu().tolist()
    else:
        pre_exp_values = torch.stack(ratio_finite_checks).cpu().tolist()
    for index, (name, is_finite) in enumerate(
        zip(
            ("current/behavior", "current/proximal", "proximal/behavior"),
            pre_exp_values[: len(log_ratios)],
            strict=False,
        )
    ):
        if not is_finite:
            log_ratio = log_ratios[index]
            raise FloatingPointError(
                f"non-finite {name} log-ratio before exp: {tensor_range(log_ratio)}"
            )
    if max_abs_log_ratio is not None and pre_exp_values[-1] > max_abs_log_ratio:
        return PolicySurrogateResult(
            None,
            None,
            current_behavior_log_ratio.detach(),
            None,
            None,
            None,
            observed_max_abs.detach(),
            "max_abs_log_ratio",
        )

    current_behavior_ratio = current_behavior_log_ratio.exp()
    approx_kl = (current_behavior_ratio - 1.0 - current_behavior_log_ratio).mean()
    clipping_ratio = (
        current_proximal_log_ratio.exp()
        if current_proximal_log_ratio is not None
        else current_behavior_ratio
    )
    importance_weight = (
        proximal_behavior_log_ratio.exp()
        if proximal_behavior_log_ratio is not None
        else torch.ones_like(current_behavior_ratio)
    )
    post_exp_finite = [torch.isfinite(current_behavior_ratio).all()]
    if proximal_logprob is not None:
        post_exp_finite.extend(
            (torch.isfinite(clipping_ratio).all(), torch.isfinite(importance_weight).all())
        )
    post_exp_values = torch.stack([*post_exp_finite, approx_kl.detach()]).cpu().tolist()
    if not post_exp_values[0]:
        raise FloatingPointError(
            "non-finite current/behavior policy ratio after exp: "
            f"log_ratio_min={current_behavior_log_ratio.min().item():.6g} "
            f"log_ratio_max={current_behavior_log_ratio.max().item():.6g}"
        )
    if proximal_logprob is not None and not post_exp_values[1]:
        raise FloatingPointError("non-finite current/proximal policy ratio after exp")
    if proximal_logprob is not None and not post_exp_values[2]:
        raise FloatingPointError("non-finite proximal/behavior importance ratio after exp")
    if target_kl is not None and post_exp_values[-1] > target_kl:
        return PolicySurrogateResult(
            None,
            None,
            current_behavior_log_ratio.detach(),
            current_behavior_ratio.detach(),
            None,
            approx_kl.detach(),
            observed_max_abs.detach(),
            "target_kl",
        )

    surrogate = importance_weight * torch.min(
        clipping_ratio * advantages,
        clipping_ratio.clamp(1.0 - clip, 1.0 + clip) * advantages,
    )
    return PolicySurrogateResult(
        -surrogate.mean(),
        clipping_ratio.detach(),
        current_behavior_log_ratio.detach(),
        current_behavior_ratio.detach(),
        importance_weight.detach(),
        approx_kl.detach(),
        observed_max_abs.detach(),
        None,
    )


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (GAE) advantages and lambda-returns.

    All inputs have time-major shape ``[steps, envs]`` except ``next_value``
    with shape ``[envs]``. ``dones`` may be boolean or float (1.0 = terminal).
    """
    if rewards.ndim != 2 or values.shape != rewards.shape or dones.shape != rewards.shape:
        raise ValueError(
            f"rewards {tuple(rewards.shape)}, values {tuple(values.shape)}, and dones "
            f"{tuple(dones.shape)} must share 2D shape [steps, envs]"
        )
    if next_value.shape != (rewards.shape[1],):
        raise ValueError(
            f"next_value shape {tuple(next_value.shape)} must match ({rewards.shape[1]},)"
        )
    rewards_f = rewards.float()
    values_f = values.float()
    next_value_f = next_value.float()
    dones_f = dones.float() if dones.dtype == torch.bool else dones.float()
    steps = rewards_f.shape[0]
    advantages = torch.zeros_like(rewards_f)
    last_gae = torch.zeros_like(next_value_f)
    for step in reversed(range(steps)):
        following = next_value_f if step == steps - 1 else values_f[step + 1]
        nonterminal = 1.0 - dones_f[step]
        delta = rewards_f[step] + gamma * following * nonterminal - values_f[step]
        last_gae = delta + gamma * gae_lambda * nonterminal * last_gae
        advantages[step] = last_gae
    return advantages, advantages + values_f


class PolicyUpdateMetrics:
    """Accumulates PPO ratio / KL / clipfrac diagnostics across minibatches."""

    def __init__(self, clip: float) -> None:
        self.clip = float(clip)
        self.totals: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self.extrema: dict[str, float] = {}

    def _mean(self, name: str, value: torch.Tensor) -> None:
        self.totals[name] = self.totals.get(name, 0.0) + float(value.double().sum().item())
        self.counts[name] = self.counts.get(name, 0) + int(value.numel())

    def _maximum(self, name: str, value: torch.Tensor) -> None:
        self.extrema[name] = max(self.extrema.get(name, -math.inf), float(value.max().item()))

    @torch.no_grad()
    def add(
        self,
        result: PolicySurrogateResult,
        new_logprob: torch.Tensor,
        behavior_logprob: torch.Tensor,
        proximal_logprob: torch.Tensor | None,
    ) -> None:
        logs = {"current_behavior": new_logprob - behavior_logprob}
        if proximal_logprob is not None:
            logs["current_proximal"] = new_logprob - proximal_logprob
            logs["proximal_behavior"] = proximal_logprob - behavior_logprob
        for name, log_ratio in logs.items():
            self._maximum(f"train/{name}_max_abs_log_ratio", log_ratio.abs())
        self._maximum("train/max_abs_log_ratio", result.max_abs_log_ratio)
        clipping_log_ratio = logs.get("current_proximal", logs["current_behavior"])
        lower = math.log1p(-self.clip) if self.clip < 1.0 else -math.inf
        self._mean(
            "train/clipfrac_all",
            (clipping_log_ratio < lower) | (clipping_log_ratio > math.log1p(self.clip)),
        )
        if result.current_behavior_approx_kl is not None:
            n = int(new_logprob.numel())
            key = "train/current_behavior_approx_kl"
            self.totals[key] = (
                self.totals.get(key, 0.0) + float(result.current_behavior_approx_kl.item()) * n
            )
            self.counts[key] = self.counts.get(key, 0) + n
        if result.proximal_behavior_ratio is not None:
            ratio = result.proximal_behavior_ratio
            self._mean("train/proximal_behavior_ratio_mean", ratio)
            self._mean("train/proximal_behavior_ratio_second_moment", ratio.double().square())
            self._maximum("train/proximal_behavior_ratio_max", ratio)
            key = "train/proximal_behavior_ratio_min"
            self.extrema[key] = min(self.extrema.get(key, math.inf), float(ratio.min().item()))

    def metrics(self) -> dict[str, float]:
        result = {key: value / self.counts[key] for key, value in self.totals.items()}
        result.update(self.extrema)
        second = result.pop("train/proximal_behavior_ratio_second_moment", None)
        if second is not None:
            mean = result["train/proximal_behavior_ratio_mean"]
            result["train/proximal_behavior_ratio_std"] = math.sqrt(max(second - mean**2, 0.0))
            result["train/proximal_behavior_ratio_ess_fraction"] = mean**2 / max(second, 1e-30)
        return result
