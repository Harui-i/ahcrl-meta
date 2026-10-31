from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from ahcrl.contests.ahc074.model import PPOModel
from ahcrl.contests.ahc074.ppo_state import PolicyEWMA, RewardScaler
from ahcrl.contests.ahc074.train_ppo import (
    advantages_and_returns,
    completed_order_metrics,
    main,
    parse_args,
)

ROOT = Path(__file__).resolve().parents[3]


def test_completed_order_success_metrics() -> None:
    assert completed_order_metrics([]) == {}
    metrics = completed_order_metrics(
        [
            [0, 100, 1024, 101],
            [512, 200, 1024, 201],
            [1024, 300, 1024, 301],
        ]
    )
    assert metrics["episode/order_success_count_mean"] == 512.0
    assert metrics["episode/order_success_count_sum"] == 1536.0
    assert metrics["episode/order_success_count_min"] == 0.0
    assert metrics["episode/order_success_count_max"] == 1024.0
    assert metrics["episode/order_success_count_std"] == pytest.approx((2 / 3) ** 0.5 * 512)
    assert metrics["episode/order_success_rate_mean"] == 0.5
    assert metrics["episode/order_success_rate_min"] == 0.0
    assert metrics["episode/order_success_rate_max"] == 1.0
    assert metrics["episode/order_success_rate_std"] == pytest.approx((1 / 6) ** 0.5)
    single = completed_order_metrics([[0, 10, 1024, 10]])
    assert single["episode/order_success_rate_std"] == 0.0
    assert single["episode/order_success_count_std"] == 0.0


def test_config_and_rejected_overrides() -> None:
    args = parse_args(["--config", str(ROOT / "contests/ahc-074/configs/ppo_train.toml")])
    assert args.optimizer == "modula" and args.lr == 0.0005
    assert args.gamma == 1 and args.weight_decay == 0
    assert args.wandb_project == "ahcrl-meta-ahc074"
    for flags in (
        ["--weight-decay", "0.1"],
        ["--gamma", "0.99"],
        ["--lr", "nan"],
        ["--max-moves-per-order", "385"],
        ["--model-hidden-dim", "0"],
    ):
        with pytest.raises(ValueError):
            parse_args(flags)


def test_gae_bootstrap_and_terminal() -> None:
    rewards = torch.tensor([[-1.0, -1.0], [-384.0, -1.0]])
    values = torch.zeros_like(rewards)
    dones = torch.tensor([[False, False], [True, False]])
    advantages, returns = advantages_and_returns(
        rewards, values, dones, torch.tensor([99.0, 5.0]), 1.0
    )
    torch.testing.assert_close(returns, torch.tensor([[-385.0, 3.0], [-384.0, 4.0]]))
    torch.testing.assert_close(advantages, returns)


def test_ewma_and_scaler_roundtrip() -> None:
    policy = PPOModel().policy
    ewma = PolicyEWMA(policy, 256.0)
    with torch.no_grad():
        for parameter in policy.parameters():
            parameter.add_(0.1)
    ewma.update(policy)
    restored = PolicyEWMA(policy, 256.0)
    restored.load_state_dict(ewma.state_dict())
    for a, b in zip(ewma.model.parameters(), restored.model.parameters(), strict=True):
        torch.testing.assert_close(a, b)
    scaler = RewardScaler()
    scaler.scale(torch.tensor([-1.0, -384.0]))
    copy = RewardScaler()
    copy.load_state_dict(scaler.state_dict())
    torch.testing.assert_close(scaler.scale(torch.tensor([-2.0])), copy.scale(torch.tensor([-2.0])))


def test_training_and_resume_preserve_state(tmp_path: Path) -> None:
    smoke = ROOT / "contests/ahc-074/configs/ppo_smoke.toml"
    first = main(
        [
            "--config",
            str(smoke),
            "--artifact-dir",
            str(tmp_path),
            "--total-steps",
            "64",
            "--no-eval-enabled",
        ]
    )
    payload = torch.load(first / "checkpoint_latest.pt", weights_only=False)
    assert payload["config"]["lr"] == 0.0005
    second = main(["--resume-dir", str(first), "--total-steps", "128"])
    restored = torch.load(second / "checkpoint_latest.pt", weights_only=False)
    assert first != second
    assert restored["progress"] == {"global_step": 128, "update": 2}
    assert restored["optimizer"]["step_count"] > payload["optimizer"]["step_count"]
    assert restored["extras"]["ewma"]["weight"] > payload["extras"]["ewma"]["weight"]
    assert restored["extras"]["reward_scaler"]["count"] == 128
    assert (
        restored["extras"]["seed_cursor"]["next_seed_start"]
        > payload["extras"]["seed_cursor"]["next_seed_start"]
    )
    assert restored["extras"]["parent_run"] == str(first)
    assert json.loads((second / "config.json").read_text())["lr"] == 0.0005
    with pytest.raises(ValueError, match="disallowed"):
        parse_args(["--resume-dir", str(first), "--lr", "0.001"])
