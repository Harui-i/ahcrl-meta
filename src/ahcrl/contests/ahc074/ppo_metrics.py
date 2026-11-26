"""PPO diagnostics, including minibatches rejected by the trust-region guard."""

from __future__ import annotations

import math

import torch

from ahcrl.training.ppo import PolicySurrogateResult


class PolicyMetrics:
    def __init__(self, clip: float) -> None:
        self.clip = clip
        self.totals: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self.extrema: dict[str, float] = {}

    def _mean(self, name: str, value: torch.Tensor) -> None:
        self.totals[name] = self.totals.get(name, 0.0) + float(value.double().sum())
        self.counts[name] = self.counts.get(name, 0) + value.numel()

    def _maximum(self, name: str, value: torch.Tensor) -> None:
        self.extrema[name] = max(self.extrema.get(name, -math.inf), float(value.max()))

    @torch.no_grad()
    def add(
        self,
        result: PolicySurrogateResult,
        new_logprob: torch.Tensor,
        behavior_logprob: torch.Tensor,
        proximal_logprob: torch.Tensor | None,
    ) -> dict[str, float]:
        logs = {"current_behavior": new_logprob - behavior_logprob}
        if proximal_logprob is not None:
            logs["current_proximal"] = new_logprob - proximal_logprob
            logs["proximal_behavior"] = proximal_logprob - behavior_logprob
        stop = {}
        for name, log_ratio in logs.items():
            key = f"train/{name}_max_abs_log_ratio"
            self._maximum(key, log_ratio.abs())
            if result.stop_reason:
                stop[f"ppo/stop_{name}_log_ratio_min"] = float(log_ratio.min())
                stop[f"ppo/stop_{name}_log_ratio_max"] = float(log_ratio.max())
        self._maximum("train/max_abs_log_ratio", result.max_abs_log_ratio)
        clipping_log_ratio = logs.get("current_proximal", logs["current_behavior"])
        lower = math.log1p(-self.clip) if self.clip < 1 else -math.inf
        self._mean(
            "train/clipfrac",
            (clipping_log_ratio < lower) | (clipping_log_ratio > math.log1p(self.clip)),
        )
        # Never exponentiate a ratio rejected by the shared numerical guard.
        if result.current_behavior_approx_kl is not None:
            n = new_logprob.numel()
            key = "train/current_behavior_approx_kl"
            self.totals[key] = (
                self.totals.get(key, 0.0) + float(result.current_behavior_approx_kl) * n
            )
            self.counts[key] = self.counts.get(key, 0) + n
        if proximal_logprob is not None:
            self._mean("train/behavior_proximal_approx_kl", -logs["proximal_behavior"])
        if result.proximal_behavior_ratio is not None:
            ratio = result.proximal_behavior_ratio
            self._mean("train/proximal_behavior_ratio_mean", ratio)
            self._mean("train/proximal_behavior_ratio_second_moment", ratio.double().square())
            self._maximum("train/proximal_behavior_ratio_max", ratio)
            key = "train/proximal_behavior_ratio_min"
            self.extrema[key] = min(self.extrema.get(key, math.inf), float(ratio.min()))
        return stop

    def metrics(self) -> dict[str, float]:
        result = {key: value / self.counts[key] for key, value in self.totals.items()}
        result.update(self.extrema)
        second = result.pop("train/proximal_behavior_ratio_second_moment", None)
        if second is not None:
            mean = result["train/proximal_behavior_ratio_mean"]
            result["train/proximal_behavior_ratio_std"] = math.sqrt(max(second - mean**2, 0))
            result["train/proximal_behavior_ratio_ess_fraction"] = mean**2 / max(second, 1e-30)
        return result


def value_metrics(values: torch.Tensor, returns: torch.Tensor) -> dict[str, float]:
    """Compare rollout predictions to fixed lambda-return targets before training."""
    residual = returns - values
    variance = returns.var(unbiased=False)
    metrics = {
        "train/value_mse_before": float(residual.square().mean()),
        "train/value_bias_before": float((values - returns).mean()),
    }
    # Explained variance is undefined for constant targets; omit it in that case.
    if variance > 0:
        metrics["train/explained_variance"] = float(1 - residual.var(unbiased=False) / variance)
    for name, tensor in (("value", values), ("return", returns), ("advantage", residual)):
        for statistic, value in (
            ("mean", tensor.mean()),
            ("std", tensor.std(unbiased=False)),
            ("min", tensor.min()),
            ("max", tensor.max()),
        ):
            metrics[f"rollout/{name}_{statistic}"] = float(value)
    return metrics
