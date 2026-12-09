import math

import torch
from torch import nn

from ahcrl.contests.ahc061.encoder import (
    ACTION_FEATURE_DIM,
    CRITIC_FEATURE_SHAPE,
    LEVEL_PLANE_COUNT,
    LEVEL_PLANE_START,
    MAX_PLAYERS,
    NUM_PLANES,
    OWNER_PLANE_COUNT,
    OWNER_PLANE_START,
    POSITION_PLANE_COUNT,
    POSITION_PLANE_START,
    TYPED_NUM_PLANES,
)
from ahcrl.contests.ahc061.token_model import TokenPolicy, TokenValue
from ahcrl.nn.modula import ModularLinear, ModularReadoutLinear
from ahcrl.nn.observation import (
    CategoricalPlaneAdapter,
    CategoricalPlaneGroup,
    RunningObservationNormalizer,
)
from ahcrl.nn.trunk import make_trunk

AHC061_CATEGORICAL_GROUPS = (
    CategoricalPlaneGroup(
        "owner",
        OWNER_PLANE_START,
        OWNER_PLANE_COUNT,
        embedding_dim=OWNER_PLANE_COUNT,
    ),
    CategoricalPlaneGroup(
        "level",
        LEVEL_PLANE_START,
        LEVEL_PLANE_COUNT,
        implicit_zero=True,
        embedding_dim=LEVEL_PLANE_COUNT + 1,
    ),
    CategoricalPlaneGroup(
        "position",
        POSITION_PLANE_START,
        POSITION_PLANE_COUNT,
        implicit_zero=True,
        embedding_dim=POSITION_PLANE_COUNT + 1,
    ),
)


class _FeatureNetwork(nn.Module):
    def __init__(
        self,
        in_channels: int = NUM_PLANES,
        channels: int = 64,
        blocks: int = 4,
        kernel_size: int = 3,
        global_context: bool = False,
        grid_attention: bool = False,
    ) -> None:
        super().__init__()
        if in_channels != NUM_PLANES:
            raise ValueError(f"AHC061 expects {NUM_PLANES} input planes, got {in_channels}")
        self.input_adapter = CategoricalPlaneAdapter(in_channels, AHC061_CATEGORICAL_GROUPS)
        if self.input_adapter.output_channels != TYPED_NUM_PLANES:
            raise AssertionError("AHC061 categorical adapter width is inconsistent")
        self.cell_encoder = nn.Sequential(
            ModularLinear(TYPED_NUM_PLANES, channels * 4),
            nn.GELU(),
            ModularLinear(channels * 4, channels),
        )
        self.trunk = make_trunk(
            in_channels=channels,
            channels=channels,
            blocks=blocks,
            kernel_size=kernel_size,
            global_context=global_context,
            grid_attention=grid_attention,
        )

    def _trunk_features(self, x: torch.Tensor) -> torch.Tensor:
        adapted = self.input_adapter(x)
        cells = adapted.permute(0, 2, 3, 1)
        cells = self.cell_encoder(cells)
        encoded = cells.permute(0, 3, 1, 2)
        return self.trunk(encoded)

    @torch.no_grad()
    def trunk_feature_norm_stats(self, x: torch.Tensor) -> dict[str, float]:
        h = self._trunk_features(x)
        feature_norm = h.float().pow(2).sum(dim=1).sqrt()
        return {
            "trunk_feature_norm_mean": float(feature_norm.mean().item()),
            "trunk_feature_norm_std": float(feature_norm.std(unbiased=False).item()),
            "trunk_feature_norm_max": float(feature_norm.max().item()),
        }


class QueryPolicyHead(nn.Module):
    """State-dependent global query x action-feature key head with QK-Norm and residual readout."""

    def __init__(
        self,
        channels: int,
        action_feature_dim: int = ACTION_FEATURE_DIM,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.action_feature_dim = action_feature_dim
        self.scale = 1.0 / math.sqrt(float(channels))
        # Use AdaptiveMaxPool2d instead of BF16 amax to avoid compiled backward NaN.
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.query_mlp = nn.Sequential(
            ModularLinear(channels * 3, channels * 2),
            nn.GELU(),
            ModularLinear(channels * 2, channels),
        )
        self.query_norm = nn.LayerNorm(channels)
        self.key_mlp = nn.Sequential(
            ModularLinear(channels + action_feature_dim, channels),
            nn.GELU(),
            ModularLinear(channels, channels),
        )
        self.rel_proj = ModularLinear(channels, channels)
        self.key_norm = nn.LayerNorm(channels)
        self.readout = ModularReadoutLinear(channels, 1, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        raw_planes: torch.Tensor,
        action_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if action_features is None:
            action_features = torch.zeros(
                (h.shape[0], self.action_feature_dim, h.shape[2], h.shape[3]),
                device=h.device,
                dtype=h.dtype,
            )
            legal = torch.ones(
                (h.shape[0], h.shape[2], h.shape[3], 1),
                device=h.device,
                dtype=h.dtype,
            )
        else:
            # Channels 4..9 are the 5 mutually exclusive action-type flags (sum == 1 iff legal).
            legal = (
                action_features[:, 4:9].sum(dim=1).clamp(0.0, 1.0).unsqueeze(-1).to(dtype=h.dtype)
            )
        avg_h = h.mean(dim=(-2, -1))
        max_h = self.max_pool(h).flatten(1)
        pos0_mask = raw_planes[:, POSITION_PLANE_START : POSITION_PLANE_START + 1].to(dtype=h.dtype)
        pos0_h = (h * pos0_mask).sum(dim=(-2, -1))
        global_ctx = torch.cat((avg_h, max_h, pos0_h), dim=1)
        query = self.query_norm(self.query_mlp(global_ctx))

        action_in = torch.cat((h, action_features.to(dtype=h.dtype)), dim=1).permute(0, 2, 3, 1)
        key = self.key_mlp(action_in)
        legal_count = legal.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
        legal_mean = (key * legal).sum(dim=(1, 2), keepdim=True) / legal_count
        key = self.key_norm(key + self.rel_proj(key - legal_mean))

        dot_logits = (key * query[:, None, None, :]).sum(dim=-1) * self.scale
        res_logits = self.readout(key).squeeze(-1)
        return (dot_logits + res_logits).flatten(1)


class PolicyNetwork(_FeatureNetwork):
    def __init__(
        self,
        in_channels: int = NUM_PLANES,
        channels: int = 64,
        blocks: int = 4,
        kernel_size: int = 3,
        global_context: bool = False,
        grid_attention: bool = False,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            channels=channels,
            blocks=blocks,
            kernel_size=kernel_size,
            global_context=global_context,
            grid_attention=grid_attention,
        )
        self.policy = QueryPolicyHead(channels=channels)

    def forward(
        self,
        x: torch.Tensor,
        action_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.policy(self._trunk_features(x), x, action_features)


class ValueNetwork(_FeatureNetwork):
    def __init__(
        self,
        in_channels: int = NUM_PLANES,
        channels: int = 64,
        blocks: int = 4,
        kernel_size: int = 3,
        global_context: bool = False,
        grid_attention: bool = False,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            channels=channels,
            blocks=blocks,
            kernel_size=kernel_size,
            global_context=global_context,
            grid_attention=grid_attention,
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # Keep the index-based max-pool backward. Replacing this with BF16
        # amax can make Inductor compare a rounded max with unrounded fused
        # inputs, lose all ties, and divide by zero in backward.
        # See docs/torch_compile_max_pooling.md; amax also splits tie gradients
        # whereas AdaptiveMaxPool2d sends them to the saved winning index.
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        stats_channels = in_channels * 2
        pooled_channels = channels * 2
        hidden_channels = channels * 2
        player_embedding_channels = max(8, channels // MAX_PLAYERS)
        self.critic_player_encoder = nn.Sequential(
            ModularLinear(CRITIC_FEATURE_SHAPE[1], player_embedding_channels),
            nn.ReLU(inplace=True),
        )
        self.critic_encoder = nn.Sequential(
            ModularLinear(MAX_PLAYERS * player_embedding_channels, channels),
            nn.ReLU(inplace=True),
        )
        self.mlp = nn.Sequential(
            ModularLinear(pooled_channels + stats_channels + channels, hidden_channels),
            nn.ReLU(inplace=True),
            ModularLinear(hidden_channels, hidden_channels),
            nn.ReLU(inplace=True),
            ModularReadoutLinear(hidden_channels, 1, bias=False),
        )

    def forward(
        self,
        raw_planes: torch.Tensor,
        critic_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self._trunk_features(raw_planes)
        avg_features = self.avg_pool(h).flatten(1)
        max_features = self.max_pool(h).flatten(1)
        plane_mean = raw_planes.mean(dim=(-2, -1))
        plane_max = raw_planes.amax(dim=(-2, -1))
        features = [avg_features, max_features, plane_mean, plane_max]
        if critic_features is None:
            critic_features = torch.zeros(
                (h.shape[0], *CRITIC_FEATURE_SHAPE),
                device=h.device,
                dtype=h.dtype,
            )
        critic_embedding = self.critic_player_encoder(critic_features).flatten(1)
        features.append(self.critic_encoder(critic_embedding))
        features = torch.cat(features, dim=1)
        return self.mlp(features)


class PPOModel(nn.Module):
    """独立した policy/value network を PPO 学習用に束ねるコンテナ。"""

    def __init__(
        self,
        in_channels: int = NUM_PLANES,
        channels: int = 64,
        blocks: int = 4,
        critic_channels: int | None = None,
        kernel_size: int = 3,
        global_context: bool = False,
        grid_attention: bool = False,
        token_heads: int = 0,
    ) -> None:
        super().__init__()
        self.observation_normalizer: RunningObservationNormalizer | None = None
        value_channels = (
            channels if critic_channels is None or critic_channels <= 0 else critic_channels
        )
        # actor と critic は名前付きの独立した network として保持する。
        # このコンテナが共有するのは前処理状態と PPO 用の補助 API だけである。
        if token_heads:
            self.policy = TokenPolicy(channels, blocks, token_heads)
            self.value = TokenValue(value_channels, blocks, token_heads)
            return
        self.policy = PolicyNetwork(
            in_channels=in_channels,
            channels=channels,
            blocks=blocks,
            kernel_size=kernel_size,
            global_context=global_context,
            grid_attention=grid_attention,
        )
        self.value = ValueNetwork(
            in_channels=in_channels,
            channels=value_channels,
            blocks=blocks,
            kernel_size=kernel_size,
            global_context=global_context,
            grid_attention=grid_attention,
        )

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

    @torch.no_grad()
    def trunk_feature_norm_stats(self, x: torch.Tensor) -> dict[str, float]:
        return self.policy.trunk_feature_norm_stats(x)
