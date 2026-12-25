from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from ahcrl.contests.ahc074 import train_ppo
from ahcrl.contests.ahc074.evaluate import evaluation_order_metrics
from ahcrl.contests.ahc074.model import PPOModel
from ahcrl.contests.ahc074.ppo_metrics import PolicyMetrics, value_metrics
from ahcrl.contests.ahc074.ppo_state import PolicyEWMA
from ahcrl.contests.ahc074.train_ppo import (
    advantages_and_returns,
    completed_order_metrics,
    main,
    parse_args,
)
from ahcrl.contests.ahc074.train_supervised import parse_args as parse_supervised_args
from ahcrl.envs.rust_vec_env import StepResult
from ahcrl.training import RunningRewardScaler
from ahcrl.training.ppo import policy_surrogate

ROOT = Path(__file__).resolve().parents[3]


def test_policy_metrics_include_rejected_minibatch_without_exp() -> None:
    stats = PolicyMetrics(0.2)
    for log_ratio in (torch.zeros(2), torch.tensor([1000.0, 0.0])):
        behavior = torch.zeros_like(log_ratio)
        proximal = -log_ratio
        result = policy_surrogate(
            new_logprob=behavior,
            behavior_logprob=behavior,
            proximal_logprob=proximal,
            advantages=torch.ones_like(log_ratio),
            clip=0.2,
            max_abs_log_ratio=10.0,
        )
        stop = stats.add(result, behavior, behavior, proximal)
    metrics = stats.metrics()
    assert metrics["train/clipfrac"] == 0.25
    assert metrics["train/current_behavior_approx_kl"] == 0
    assert metrics["train/max_abs_log_ratio"] == 1000
    assert metrics["train/current_proximal_max_abs_log_ratio"] == 1000
    assert metrics["train/current_behavior_max_abs_log_ratio"] == 0
    assert stop["ppo/stop_current_proximal_log_ratio_max"] == 1000
    assert metrics["train/proximal_behavior_ratio_ess_fraction"] == 1
    assert all(np.isfinite(value) for value in metrics.values())


def test_value_metrics_distinguish_bias_from_explained_variance() -> None:
    targets = torch.tensor([1.0, 3.0])
    metrics = value_metrics(targets + 2, targets)
    assert metrics["train/explained_variance"] == 1
    assert metrics["train/value_mse_before"] == 4
    assert metrics["train/value_bias_before"] == 2
    assert metrics["rollout/return_std"] == 1
    assert "train/explained_variance" not in value_metrics(targets, torch.ones(2))


def test_policy_metrics_weight_samples_and_use_proximal_for_clipping() -> None:
    stats = PolicyMetrics(0.2)
    ratios = torch.tensor([1.0, 1.5, 0.5])
    for ratio in (ratios[:2], ratios[2:]):
        behavior = torch.zeros_like(ratio)
        proximal = ratio.log()
        result = policy_surrogate(
            new_logprob=behavior,
            behavior_logprob=behavior,
            proximal_logprob=proximal,
            advantages=torch.ones_like(ratio),
            clip=0.2,
        )
        stats.add(result, behavior, behavior, proximal)
    metrics = stats.metrics()
    assert metrics["train/current_behavior_approx_kl"] == 0
    assert metrics["train/clipfrac"] == pytest.approx(2 / 3)
    assert metrics["train/proximal_behavior_ratio_mean"] == pytest.approx(1)
    assert metrics["train/proximal_behavior_ratio_std"] == pytest.approx((1 / 6) ** 0.5)
    assert metrics["train/proximal_behavior_ratio_ess_fraction"] == pytest.approx(6 / 7)


@pytest.mark.parametrize("parse", [parse_args, parse_supervised_args])
def test_wandb_tags_from_config_and_cli(tmp_path: Path, parse) -> None:
    config = tmp_path / "tags.toml"
    config.write_text('[wandb]\ntags = ["experiment-a", "nnue-256"]\n')
    assert parse(["--config", str(config)]).wandb_tags == ["experiment-a", "nnue-256"]
    assert parse(["--config", str(config), "--wandb-tags", "override"]).wandb_tags == ["override"]
    assert parse(["--config", str(config), "--wandb-tags"]).wandb_tags == []
    for value in ('"not-a-list"', '["valid", 1]'):
        config.write_text(f"[wandb]\ntags = {value}\n")
        with pytest.raises(ValueError, match="wandb_tags"):
            parse(["--config", str(config)])


def test_evaluation_order_statistics() -> None:
    metrics = evaluation_order_metrics([[0, 1024, 1024, 1500], [512, 3072, 1024, 3500]])
    assert metrics["eval/order_success_rate_mean"] == 0.75
    assert metrics["eval/order_success_rate_std"] == 0.25
    assert metrics["eval/order_success_count_sum"] == 1536
    assert metrics["eval/order_count_sum"] == 2048
    assert metrics["eval/moves_per_order_mean"] == 2
    assert metrics["eval/moves_per_order_min"] == 1
    assert metrics["eval/moves_per_order_max"] == 3
    assert metrics["eval/moves_per_order_std"] == 1
    assert metrics["eval/env_steps"] == 5000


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
    assert args.max_abs_log_ratio == 20.0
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


@pytest.mark.parametrize("stop_after", [0, 1])
@pytest.mark.parametrize("reason", ["max_abs_log_ratio", "target_kl"])
def test_trust_region_stop_freezes_actor_but_trains_critic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop_after: int, reason: str
) -> None:
    state = {}
    build = train_ppo.build_optimizer

    def build_optimizer(**kwargs):
        state["model"] = kwargs["model"]
        return build(**kwargs)

    def build_ewma(*args):
        state["ewma"] = PolicyEWMA(*args)
        return state["ewma"]

    calls = 0

    def surrogate(**kwargs):
        nonlocal calls
        result = policy_surrogate(**kwargs)
        calls += 1
        if calls <= stop_after:
            assert result.loss is not None
            return result
        state["policy_at_stop"] = {
            key: value.clone() for key, value in state["model"].policy.state_dict().items()
        }
        state["critic_at_stop"] = {
            key: value.clone() for key, value in state["model"].critic.state_dict().items()
        }
        state["ewma_at_stop"] = state["ewma"].state_dict()
        return replace(result, loss=None, stop_reason=reason)

    monkeypatch.setattr(train_ppo, "build_optimizer", build_optimizer)
    monkeypatch.setattr(train_ppo, "PolicyEWMA", build_ewma)
    monkeypatch.setattr(train_ppo, "policy_surrogate", surrogate)
    run = main(
        [
            "--config",
            str(ROOT / "contests/ahc-074/configs/ppo_smoke.toml"),
            "--artifact-dir",
            str(tmp_path),
            "--total-steps",
            "64",
            "--epochs",
            "2",
            "--minibatch-size",
            "16",
            "--no-eval-enabled",
        ]
    )
    assert calls == stop_after + 1
    for key, value in state["model"].policy.state_dict().items():
        torch.testing.assert_close(value, state["policy_at_stop"][key], rtol=0, atol=0)
    assert any(
        not torch.equal(value, state["critic_at_stop"][key])
        for key, value in state["model"].critic.state_dict().items()
    )
    current_ewma = state["ewma"].state_dict()
    assert current_ewma["age"] == state["ewma_at_stop"]["age"]
    assert current_ewma["weight"] == state["ewma_at_stop"]["weight"]
    for current, before in zip(
        current_ewma["parameters"], state["ewma_at_stop"]["parameters"], strict=True
    ):
        torch.testing.assert_close(current, before, rtol=0, atol=0)
    metrics = json.loads((run / "metrics.jsonl").read_text().splitlines()[0])
    assert metrics["train/actor_optimizer_steps_this_update"] == stop_after
    assert metrics["train/critic_optimizer_steps_this_update"] == 8
    assert metrics["train/processed_fraction"] == 1
    assert metrics["train/actor_processed_fraction"] == stop_after / 8
    assert metrics["ppo/stop_reason"] == reason
    assert "loss/value" in metrics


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
    scaler = RunningRewardScaler(epsilon=1.0)
    scaler.scale(torch.tensor([-1.0, -384.0]))
    copy = RunningRewardScaler(epsilon=1.0)
    copy.load_state_dict(scaler.state_dict())
    torch.testing.assert_close(scaler.scale(torch.tensor([-2.0])), copy.scale(torch.tensor([-2.0])))


@pytest.mark.parametrize("rollout_steps,total_steps", [(4, 8), (2, 5)])
def test_padding_waits_without_reset_and_counts_only_live_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rollout_steps: int, total_steps: int
) -> None:
    class Env:
        def __init__(self) -> None:
            self.obs = {
                "order": np.tile(np.arange(9, dtype=np.uint8), (2, 8, 1)),
                "target": np.zeros((2, 8), dtype=np.uint8),
                "global": np.zeros((2, 4), dtype=np.float32),
                "group": np.zeros((2, 1), dtype=np.uint8),
            }
            self.ages = np.zeros(2, dtype=np.int64)
            self.events: list[tuple[str, list[bool]]] = []

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def step_mask(self, active, actions):
            del actions
            self.events.append(("step", active.tolist()))
            self.ages += active
            # Inactive slots deliberately return stale terminal rewards.
            return StepResult(
                self.obs,
                np.full(2, -1.0, dtype=np.float32),
                self.ages >= [1, 3],
                np.array([10, 20]),
                {"counts": np.array([[0, 1, 1024, 1], [0, 3, 1024, 3]])},
            )

        def reset_done(self, done, *_):
            self.events.append(("reset", done.tolist()))
            self.ages[done] = 0

    env = Env()
    monkeypatch.setattr(train_ppo, "make_env", lambda *_: env)
    run = main(
        [
            "--config",
            str(ROOT / "contests/ahc-074/configs/ppo_smoke.toml"),
            "--artifact-dir",
            str(tmp_path),
            "--num-envs",
            "2",
            "--rollout-steps",
            str(rollout_steps),
            "--total-steps",
            str(total_steps),
            "--no-eval-enabled",
        ]
    )
    expected = [
        ("step", [True, True]),
        ("step", [False, True]),
        ("step", [False, True]),
        ("reset", [True, True]),
        ("step", [True, True]),
        ("step", [False, True]),
        ("step", [False, True]),
    ]
    if rollout_steps == 2:
        expected = [
            ("step", [True, True]),
            ("step", [False, True]),
            ("reset", [True, False]),
            ("step", [True, True]),
        ]
    assert env.events == expected
    saved = torch.load(run / "checkpoint_latest.pt", weights_only=False)
    assert saved["progress"] == {"global_step": total_steps, "update": 2}
    assert saved["extras"]["reward_scaler"]["count"] == total_steps
    for index, line in enumerate((run / "metrics.jsonl").read_text().splitlines()):
        metrics = json.loads(line)
        assert metrics["train/mean_reward"] == -1.0
        assert "train/max_abs_log_ratio" in metrics
        assert "train/value_mse_before" in metrics
        assert metrics["train/optimizer_steps_this_update"] >= 0
        assert 0 <= metrics["train/processed_fraction"] <= 1
        assert metrics["rollout/valid_steps"] == (4 if rollout_steps == 4 else 3 - index)
        assert metrics["rollout/completed_episodes"] == (
            1 if rollout_steps == 2 and index == 0 else 2
        )
        padding = 1 / 3 if rollout_steps == 4 else 0.25 if index == 0 else 0.0
        assert metrics["rollout/padding_fraction"] == pytest.approx(padding)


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
