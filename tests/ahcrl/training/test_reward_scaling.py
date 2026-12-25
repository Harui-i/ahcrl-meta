from __future__ import annotations

import math

import pytest
import torch

from ahcrl.training import RunningRewardScaler


def test_scale_normalizes_by_running_std() -> None:
    scaler = RunningRewardScaler()
    scaled = scaler.scale(torch.tensor([[1.0, -1.0], [2.0, -2.0]]))
    assert scaled.shape == (2, 2)
    var = scaler.m2 / scaler.count
    torch.testing.assert_close(
        scaled, torch.tensor([[1.0, -1.0], [2.0, -2.0]]) / math.sqrt(var), rtol=1e-6, atol=1e-6
    )
    torch.testing.assert_close(scaled.std(unbiased=False), torch.tensor(1.0), rtol=1e-6, atol=1e-6)


def test_matches_legacy_batch_merge() -> None:
    # 各バッチでstdで割る旧実装（AHC061/063/072）と同じ結果になることを固定値で確認する。
    scaler = RunningRewardScaler()
    first = scaler.scale(torch.tensor([-1.0, -3.0]))
    assert scaler.count == 2
    assert scaler.mean == pytest.approx(-2.0)
    torch.testing.assert_close(first, torch.tensor([-1.0, -3.0]) / 1.0, rtol=1e-6, atol=1e-6)
    second = scaler.scale(torch.tensor([5.0]))
    # m2 = 2 + ((5 - -2)^2 * 2 * 1 / 3) = 2 + 98/3; var = (2 + 98/3) / 3
    expected_std = ((2.0 + 98.0 / 3.0) / 3.0) ** 0.5
    torch.testing.assert_close(second, torch.tensor([5.0]) / expected_std, rtol=1e-6, atol=1e-6)


def test_epsilon_one_only_shrinks_wide_distributions() -> None:
    scaler = RunningRewardScaler(epsilon=1.0)
    scaled = scaler.scale(torch.tensor([-1.0, 1.0]))  # std=1 → 変更なし
    torch.testing.assert_close(scaled, torch.tensor([-1.0, 1.0]))
    scaled = scaler.scale(torch.tensor([-384.0, 384.0]))  # std>1 → 縮尺のみ、増幅なし
    assert (scaled.abs() < torch.tensor([384.0, 384.0])).all()
    assert scaler.std >= 1.0


def test_empty_batch_is_noop() -> None:
    scaler = RunningRewardScaler()
    scaler.scale(torch.tensor([1.0, -1.0]))
    count, m2 = scaler.count, scaler.m2
    empty = scaler.scale(torch.tensor([]))
    assert empty.numel() == 0
    assert (scaler.count, scaler.m2) == (count, m2)


def test_state_dict_round_trip() -> None:
    scaler = RunningRewardScaler()
    scaler.scale(torch.tensor([-1.0, -384.0]))
    restored = RunningRewardScaler()
    restored.load_state_dict(scaler.state_dict())
    assert restored.state_dict() == scaler.state_dict()
    torch.testing.assert_close(
        scaler.scale(torch.tensor([-2.0])), restored.scale(torch.tensor([-2.0]))
    )


def test_load_state_dict_without_epsilon_keeps_constructor_value() -> None:
    # AHC074系チェックポイント（epsilon保存なし）は構築時epsilonを維持する。
    scaler = RunningRewardScaler(epsilon=1.0)
    scaler.load_state_dict({"count": 2, "mean": 0.0, "m2": 0.5})  # 逐次std=0.5 < epsilon
    assert scaler.epsilon == 1.0
    scaler.update(torch.tensor([0.0]))
    assert scaler.std == pytest.approx(1.0)  # std≈0.41だがepsilonで下限化
    scaled = scaler.scale(torch.tensor([-2.0]))
    torch.testing.assert_close(scaled, torch.tensor([-2.0]) / scaler.std, rtol=1e-6, atol=1e-6)


def test_load_rejects_per_mu_state() -> None:
    scaler = RunningRewardScaler()
    with pytest.raises(ValueError, match="cannot load per-MU reward_scaler state"):
        scaler.load_state_dict({"per_mu": True, "count": 0, "mean": 0.0, "m2": 0.0})
