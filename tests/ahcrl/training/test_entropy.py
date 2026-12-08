import math

import pytest
import torch
from torch.distributions import Categorical

from ahcrl.training import (
    ENTROPY_CONFIG_DEFAULTS,
    AdaptiveEntropyController,
    NormalizedEntropyAccumulator,
    build_entropy_controller,
    entropy_metrics,
    masked_normalized_entropy,
    mean_normalized_entropy,
    normalized_entropy,
)


def test_normalized_entropy_scales_by_log_legal_count_and_ignores_singletons() -> None:
    masks = torch.tensor(
        [
            [True, True, False, False],  # K=2, uniform -> H_norm = 1.0
            [True, True, True, True],  # K=4, uniform -> H_norm = 1.0
            [True, False, False, False],  # K=1, forced -> H_norm = 0.0 (excluded from mean)
        ]
    )
    logits = torch.zeros(3, 4, requires_grad=True)
    dist = Categorical(logits=logits.masked_fill(~masks, -1e9))
    raw = dist.entropy()

    per_sample = normalized_entropy(raw, masks.sum(dim=-1))
    assert per_sample[0].item() == pytest.approx(1.0, abs=1e-6)
    assert per_sample[1].item() == pytest.approx(1.0, abs=1e-6)
    assert per_sample[2].item() == pytest.approx(0.0, abs=1e-6)

    mean_val = masked_normalized_entropy(raw, masks)
    assert mean_val.item() == pytest.approx(1.0, abs=1e-6)
    mean_val.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_mean_normalized_entropy_returns_zero_when_all_states_forced() -> None:
    raw = torch.zeros(2, requires_grad=True)
    legal_counts = torch.tensor([1, 1])
    mean_val = mean_normalized_entropy(raw, legal_counts)
    assert mean_val.item() == pytest.approx(0.0)
    mean_val.backward()
    assert raw.grad is not None
    assert torch.all(raw.grad == 0.0)


def test_adaptive_entropy_controller_moves_coef_in_right_direction_and_round_trips() -> None:
    controller = AdaptiveEntropyController(
        initial_coef=3e-3,
        target_start=0.8,
        target_end=0.2,
        lr=0.5,
        min_coef=1e-6,
        max_coef=0.1,
    )
    assert controller.coef == pytest.approx(3e-3)
    assert controller.target_at(0.0) == pytest.approx(0.8)
    assert controller.target_at(0.5) == pytest.approx(0.5)
    assert controller.target_at(1.0) == pytest.approx(0.2)

    stats_high = controller.update(0.95, progress=0.0)
    assert stats_high["entropy_coef"] < 3e-3
    assert stats_high["normalized_entropy_error"] == pytest.approx(-0.15)

    prev_coef = controller.coef
    stats_low = controller.update(0.1, progress=0.0)
    assert stats_low["entropy_coef"] > prev_coef
    assert stats_low["normalized_entropy_error"] == pytest.approx(0.7)
    assert math.log(stats_low["entropy_coef"] / prev_coef) == pytest.approx(0.35, abs=1e-6)

    restored = AdaptiveEntropyController(
        initial_coef=1e-4,
        target_start=0.8,
        target_end=0.2,
        lr=0.5,
        min_coef=1e-6,
        max_coef=0.1,
    )
    restored.load_state_dict(controller.state_dict())
    assert restored.coef == pytest.approx(controller.coef)


def test_build_entropy_controller_and_metrics() -> None:
    base = {"entropy_coef": 0.001, **ENTROPY_CONFIG_DEFAULTS}
    assert build_entropy_controller(base) is None

    with pytest.raises(ValueError, match="entropy_target_start"):
        build_entropy_controller({**base, "entropy_target_end": 0.3})

    controller = build_entropy_controller(
        {**base, "entropy_target_start": 0.8, "entropy_target_end": 0.3, "entropy_auto_lr": 0.5}
    )
    assert controller is not None
    update_info = controller.update(0.9, progress=0.0)
    metrics = entropy_metrics(
        {"normalized_entropy": 0.9}, entropy_coef=0.001, entropy_update=update_info
    )
    assert metrics["train/entropy_coef"] == pytest.approx(0.001)
    assert metrics["train/normalized_entropy"] == pytest.approx(0.9)
    assert metrics["train/target_normalized_entropy"] == pytest.approx(0.8)
    assert metrics["train/next_entropy_coef"] < 0.001


def test_contest_trainers_parse_shared_adaptive_entropy_flags() -> None:
    from ahcrl.contests.ahc058.train_ppo import parse_args as parse_ahc058
    from ahcrl.contests.ahc061.train_ppo import parse_args as parse_ahc061
    from ahcrl.contests.ahc063.train_ppo import parse_args as parse_ahc063
    from ahcrl.contests.c_league2026_2_open.train_ppo import parse_args as parse_cleague

    shared_flags = [
        "--entropy-coef",
        "0.001",
        "--entropy-target-start",
        "0.80",
        "--entropy-target-end",
        "0.50",
        "--entropy-auto-lr",
        "1.0",
    ]
    for parser in (parse_ahc058, parse_ahc061, parse_ahc063, parse_cleague):
        args = parser(shared_flags)
        assert args.entropy_coef == pytest.approx(0.001)
        assert args.entropy_target_start == pytest.approx(0.80)
        assert args.entropy_target_end == pytest.approx(0.50)
        assert args.entropy_auto_lr == pytest.approx(1.0)
        with pytest.raises(ValueError, match="entropy_target_start"):
            parser(["--entropy-target-end", "0.50"])


def test_normalized_entropy_accumulator_weights_by_valid_state_count() -> None:
    acc = NormalizedEntropyAccumulator()
    # Minibatch 1: single forced state (K=1)
    forced_mask = torch.tensor([[True, False, False, False]])
    forced_logits = torch.zeros(1, 4, requires_grad=True)
    forced_ent = Categorical(logits=forced_logits.masked_fill(~forced_mask, -1e9)).entropy()
    mb1 = acc.add(forced_ent, forced_mask)
    assert mb1.item() == pytest.approx(0.0)
    assert acc.valid_count == 0
    assert acc.mean is None
    assert "train/normalized_entropy" not in entropy_metrics(acc.stats(), entropy_coef=0.001)

    # Minibatch 2: single two-action uniform state (K=2 -> H_norm = 1.0)
    two_mask = torch.tensor([[True, True, False, False]])
    two_logits = torch.zeros(1, 4, requires_grad=True)
    two_ent = Categorical(logits=two_logits.masked_fill(~two_mask, -1e9)).entropy()
    mb2 = acc.add(two_ent, two_mask)
    assert mb2.item() == pytest.approx(1.0, abs=1e-6)
    mb2.backward()
    assert two_logits.grad is not None
    assert torch.isfinite(two_logits.grad).all()

    # Forced minibatch must not dilute the selectable state's normalized entropy.
    assert acc.valid_count == 1
    assert acc.mean == pytest.approx(1.0, abs=1e-6)
    assert acc.stats()["normalized_entropy"] == pytest.approx(1.0, abs=1e-6)
    assert acc.stats()["normalized_entropy_valid_count"] == pytest.approx(1.0)


def test_adaptive_entropy_controller_neg_sin_schedule() -> None:
    controller = AdaptiveEntropyController(
        initial_coef=1e-4,
        target_start=0.85,
        target_end=0.15,
        target_schedule="neg_sin",
    )
    assert controller.target_at(0.0) == pytest.approx(0.85)
    assert controller.target_at(0.5) == pytest.approx(0.85 - 0.70 * math.sin(math.pi / 4.0))
    assert controller.target_at(1.0) == pytest.approx(0.15)
    # Convex downward: drops faster in the first half than linear (0.50).
    assert controller.target_at(0.5) < 0.50
    with pytest.raises(ValueError, match="target_schedule"):
        AdaptiveEntropyController(
            initial_coef=1e-4,
            target_start=0.85,
            target_end=0.15,
            target_schedule="invalid",
        )
