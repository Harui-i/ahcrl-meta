"""逐次平均・分散による報酬スケーリング（コンテスト共通）。"""

from __future__ import annotations

from typing import Any

import torch


def batch_moments(values: torch.Tensor) -> tuple[int, float, float]:
    """フラット化・FP32化したバッチの (count, mean, m2) を返す。"""
    flat = values.detach().float().flatten()
    count = int(flat.numel())
    if count == 0:
        return 0, 0.0, 0.0
    mean = float(flat.mean())
    return count, mean, float((flat - mean).square().sum())


def merge_running_moments(
    count: int,
    mean: float,
    m2: float,
    batch_count: int,
    batch_mean: float,
    batch_m2: float,
) -> tuple[int, float, float]:
    """Chanらの逐次マージ。どちらかが空ならもう一方をそのまま返す。"""
    if batch_count == 0:
        return count, mean, m2
    if count == 0:
        return batch_count, batch_mean, batch_m2
    total = count + batch_count
    delta = batch_mean - mean
    return (
        total,
        mean + delta * batch_count / total,
        m2 + batch_m2 + delta * delta * count * batch_count / total,
    )


class RunningRewardScaler:
    """報酬を報酬分布の逐次標準偏差で割る標準化器。

    stdの下限はepsilonで決まる。既定の1e-8では常にstd約1へ正規化し、
    epsilon=1.0ではstdが1を超えたときだけ縮尺する（AHC074系の使い方）。
    scaleはshape・dtypeを保ったまま epsilon下限付きstdで割った値を返す。
    """

    def __init__(self, epsilon: float = 1e-8) -> None:
        self.epsilon = epsilon
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, rewards: torch.Tensor) -> None:
        """報酬バッチを逐次統計へ取り込む。空バッチは何もしない。"""
        self.count, self.mean, self.m2 = merge_running_moments(
            self.count, self.mean, self.m2, *batch_moments(rewards)
        )

    @property
    def std(self) -> float:
        """epsilon下限を適用した逐次標準偏差。"""
        return max((self.m2 / max(self.count, 1)) ** 0.5, self.epsilon)

    def scale(self, rewards: torch.Tensor) -> torch.Tensor:
        """統計を更新し、報酬を逐次stdで割って返す。"""
        self.update(rewards)
        return rewards / self.std

    def state_dict(self) -> dict[str, float | int]:
        return {"epsilon": self.epsilon, "count": self.count, "mean": self.mean, "m2": self.m2}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("per_mu"):
            raise ValueError("cannot load per-MU reward_scaler state into RunningRewardScaler")
        # epsilon導入前のcheckpoint（AHC074系）ではepsilonは構築時値を維持する。
        self.epsilon = float(state.get("epsilon", self.epsilon))
        self.count = int(state["count"])
        self.mean = float(state["mean"])
        self.m2 = float(state["m2"])
