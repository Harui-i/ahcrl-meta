import torch
from torch import nn

from ahcrl.contests.ahc061.token_model import TokenPolicy, TokenValue
from ahcrl.nn.observation import RunningObservationNormalizer


class PPOModel(nn.Module):
    """独立した RoPE token policy/value network を PPO 学習用に束ねるコンテナ。"""

    def __init__(
        self,
        channels: int = 64,
        blocks: int = 4,
        token_heads: int = 2,
    ) -> None:
        super().__init__()
        self.observation_normalizer: RunningObservationNormalizer | None = None
        # actor と critic は名前付きの独立した network として保持する。
        # このコンテナが共有するのは前処理状態と PPO 用の補助 API だけである。
        self.policy = TokenPolicy(channels, blocks, token_heads)
        self.value = TokenValue(channels, blocks, token_heads)

    def forward(
        self,
        x: torch.Tensor,
        critic_features: torch.Tensor | None = None,
        normalize_input: bool = True,
        action_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if normalize_input and self.observation_normalizer is not None:
            x = self.observation_normalizer(x)
        return self.policy(x, action_features), self.value(x, critic_features).squeeze(-1)

    def policy_logits(
        self,
        x: torch.Tensor,
        normalize_input: bool = True,
        action_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """独立した critic を評価せずに actor の logits を計算する。"""
        if normalize_input and self.observation_normalizer is not None:
            x = self.observation_normalizer(x)
        return self.policy(x, action_features)

    def value_predictions(
        self,
        x: torch.Tensor,
        critic_features: torch.Tensor | None = None,
        normalize_input: bool = True,
    ) -> torch.Tensor:
        """独立した actor を評価せずに critic の value を計算する。"""
        if normalize_input and self.observation_normalizer is not None:
            x = self.observation_normalizer(x)
        return self.value(x, critic_features).squeeze(-1)
