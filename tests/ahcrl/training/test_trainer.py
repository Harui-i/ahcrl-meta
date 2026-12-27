"""Tests for shared PPOTrainer, PolicyEWMA, compute_gae, and RolloutBuffer.from_env_specs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from ahcrl.envs.rust_vec_env import StepResult, TensorSpec
from ahcrl.nn import MLPActorCritic
from ahcrl.training import (
    BEST_CHECKPOINT_NAME,
    PolicyEWMA,
    RolloutBuffer,
    RolloutFieldSpec,
    compute_gae,
    load_init_weights,
    run_ppo,
)


class _DummyVecEnv:
    """Fast in-memory VecEnv matching the RustVecEnv interface for PPOTrainer tests."""

    def __init__(self, num_envs: int, seed_start: int, seed_stride: int) -> None:
        self.num_envs = num_envs
        self.observation_specs = [
            TensorSpec("obs", np.dtype("<f4"), (6,)),
            TensorSpec("action_mask", np.dtype("u1"), (4,)),
        ]
        self.metric_specs: list[TensorSpec] = []
        self._steps = np.zeros(num_envs, dtype=np.int64)
        self._scores = np.zeros(num_envs, dtype=np.int64)
        self._rng = np.random.default_rng(seed_start)
        self.obs = self._make_obs()
        self.closed = False

    def _make_obs(self) -> dict[str, np.ndarray]:
        obs = self._rng.normal(size=(self.num_envs, 6)).astype(np.float32)
        mask = np.ones((self.num_envs, 4), dtype=np.uint8)
        mask[:, 3] = 0  # Test masked-out action handling
        return {"obs": obs, "action_mask": mask}

    def step(self, actions: np.ndarray) -> StepResult:
        assert np.all(actions != 3), "masked action was sampled"
        self._steps += 1
        reward = (actions == 1).astype(np.float32) + 0.1
        self._scores += (reward * 10).astype(np.int64)
        done = self._steps >= 4
        self.obs = self._make_obs()
        return StepResult(self.obs, reward, done, self._scores.copy(), {})

    def step_mask(self, active: np.ndarray, actions: np.ndarray) -> StepResult:
        self._steps[active] += 1
        reward = np.where(active, (actions == 1).astype(np.float32) + 0.1, 0.0).astype(np.float32)
        self._scores[active] += (reward[active] * 10).astype(np.int64)
        done = self._steps >= 4
        self.obs = self._make_obs()
        return StepResult(self.obs, reward, done, self._scores.copy(), {})

    def reset_done(
        self, done: np.ndarray, seed_start: int, seed_stride: int
    ) -> dict[str, np.ndarray]:
        mask = np.asarray(done, dtype=np.bool_)
        self._steps[mask] = 0
        self._scores[mask] = 0
        self.obs = self._make_obs()
        return self.obs

    def visualizer_data(self) -> list[tuple[str, str]]:
        return [("", "") for _ in range(self.num_envs)]

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> _DummyVecEnv:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def test_compute_gae_matches_manual_formula() -> None:
    rewards = torch.tensor([[1.0], [2.0]])
    values = torch.tensor([[0.5], [1.0]])
    dones = torch.tensor([[0.0], [1.0]])
    next_value = torch.tensor([99.0])
    adv, ret = compute_gae(rewards, values, dones, next_value, gamma=0.9, gae_lambda=0.5)
    # step 1: done=1 => delta1 = 2.0 - 1.0 = 1.0
    # step 0: done=0 => delta0 = 1.0 + 0.9*1.0 - 0.5 = 1.4; adv0 = 1.4 + 0.9*0.5*1.0 = 1.85
    assert torch.allclose(adv, torch.tensor([[1.85], [1.0]]))
    assert torch.allclose(ret, adv + values)


def test_policy_ewma_updates_and_roundtrips_state_dict() -> None:
    model = MLPActorCritic(obs_dim=6, action_dim=4, channels=16, blocks=1)
    ewma = PolicyEWMA(model.policy, center_of_mass=4.0)
    with torch.no_grad():
        for p in model.policy.parameters():
            p.add_(1.0)
    ewma.update(model.policy)
    assert ewma.mean_age > 0.0
    state = ewma.state_dict()
    restored = PolicyEWMA(model.policy, center_of_mass=4.0)
    restored.load_state_dict(state)
    assert restored.weight == ewma.weight
    assert restored.age == ewma.age
    for p1, p2 in zip(ewma.model.parameters(), restored.model.parameters(), strict=True):
        assert torch.allclose(p1, p2)


def test_rollout_buffer_from_env_specs() -> None:
    specs = [
        TensorSpec("board", np.dtype("u1"), (2, 2)),
        TensorSpec("global", np.dtype("<f4"), (3,)),
        TensorSpec("action_mask", np.dtype("u1"), (5,)),
    ]
    buf = RolloutBuffer.from_env_specs(
        steps=2,
        num_envs=3,
        observation_specs=specs,
        extra_fields={"actions": RolloutFieldSpec((), torch.int64, torch.device("cpu"))},
    )
    assert buf.fields["board"].dtype == torch.uint8
    assert buf.fields["global"].dtype == torch.float32
    assert buf.fields["action_mask"].dtype == torch.bool
    assert buf.fields["actions"].dtype == torch.int64


def test_run_ppo_trains_evaluates_saves_best_and_resumes(tmp_path: Path) -> None:
    def make_model(args: argparse.Namespace) -> MLPActorCritic:
        return MLPActorCritic(
            obs_dim=6,
            action_dim=4,
            channels=int(args.model_channels),
            blocks=int(args.model_blocks),
        )

    def make_env(
        num_envs: int, seed_start: int, seed_stride: int, _args: argparse.Namespace
    ) -> _DummyVecEnv:
        return _DummyVecEnv(num_envs, seed_start, seed_stride)

    defaults: dict[str, Any] = {
        "artifact_dir": tmp_path / "ppo",
        "model_channels": 16,
        "model_blocks": 1,
    }
    run_dir = run_ppo(
        model_factory=make_model,
        env_factory=make_env,
        contest_defaults=defaults,
        argv=[
            "--device",
            "cpu",
            "--no-compile",
            "--no-amp-bf16",
            "--num-envs",
            "2",
            "--rollout-steps",
            "4",
            "--total-steps",
            "16",
            "--minibatch-size",
            "4",
            "--checkpoint-interval-updates",
            "1",
            "--eval-enabled",
            "--eval-seed-num",
            "2",
            "--eval-num-envs",
            "2",
            "--eval-interval-updates",
            "1",
            "--no-wandb",
        ],
    )
    assert (run_dir / "checkpoint_latest.pt").exists()
    assert (run_dir / BEST_CHECKPOINT_NAME).exists()
    assert (run_dir / "evaluations.jsonl").exists()
    assert (run_dir / "metrics.jsonl").exists()

    metric_rows = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert metric_rows
    for required_key in (
        "train/max_abs_log_ratio",
        "train/clipfrac_all",
        "train/current_behavior_approx_kl",
        "train/proximal_behavior_ratio_mean",
        "train/proximal_behavior_ratio_ess_fraction",
    ):
        assert required_key in metric_rows[-1]

    # Resume and run 1 more update
    resumed_dir = run_ppo(
        model_factory=make_model,
        env_factory=make_env,
        contest_defaults=defaults,
        argv=[
            "--resume-dir",
            str(run_dir),
            "--total-steps",
            "24",
            "--no-wandb",
        ],
    )
    assert resumed_dir == run_dir

    # Policy-only BC checkpoint loading via load_init_weights
    bc_path = tmp_path / "bc_policy.pt"
    source_model = MLPActorCritic(obs_dim=6, action_dim=4, channels=16, blocks=1)
    torch.save({"policy": source_model.policy.state_dict()}, bc_path)
    target_model = MLPActorCritic(obs_dim=6, action_dim=4, channels=16, blocks=1)
    load_init_weights(bc_path, model=target_model, device=torch.device("cpu"))
    for p_src, p_dst in zip(
        source_model.policy.parameters(), target_model.policy.parameters(), strict=True
    ):
        assert torch.allclose(p_src, p_dst)


def test_run_ppo_persists_best_eval_score_on_final_eval_and_resume(tmp_path: Path) -> None:
    class _FixedScoreEnv(_DummyVecEnv):
        def __init__(
            self, num_envs: int, seed_start: int, seed_stride: int, fixed_score: int
        ) -> None:
            self._fixed_score = fixed_score
            super().__init__(num_envs, seed_start, seed_stride)

        def step_mask(self, active: np.ndarray, actions: np.ndarray) -> StepResult:
            self._steps[active] += 1
            reward = np.zeros(self.num_envs, dtype=np.float32)
            done = self._steps >= 2
            self._scores = np.where(done, self._fixed_score, 0).astype(np.int64)
            self.obs = self._make_obs()
            return StepResult(self.obs, reward, done, self._scores.copy(), {})

    def make_model(args: argparse.Namespace) -> MLPActorCritic:
        return MLPActorCritic(
            obs_dim=6,
            action_dim=4,
            channels=int(args.model_channels),
            blocks=int(args.model_blocks),
        )

    eval_score = {"value": 100}

    def make_env(
        num_envs: int, seed_start: int, seed_stride: int, _args: argparse.Namespace
    ) -> _FixedScoreEnv:
        return _FixedScoreEnv(num_envs, seed_start, seed_stride, eval_score["value"])

    defaults: dict[str, Any] = {
        "artifact_dir": tmp_path / "ppo",
        "model_channels": 16,
        "model_blocks": 1,
    }
    run_dir = run_ppo(
        model_factory=make_model,
        env_factory=make_env,
        contest_defaults=defaults,
        argv=[
            "--device",
            "cpu",
            "--no-compile",
            "--no-amp-bf16",
            "--num-envs",
            "2",
            "--rollout-steps",
            "4",
            "--total-steps",
            "8",
            "--minibatch-size",
            "4",
            "--eval-enabled",
            "--eval-seed-num",
            "2",
            "--eval-num-envs",
            "2",
            "--eval-interval-updates",
            "10",
            "--no-wandb",
        ],
    )

    latest_payload = torch.load(
        run_dir / "checkpoint_latest.pt", map_location="cpu", weights_only=False
    )
    best_payload = torch.load(
        run_dir / BEST_CHECKPOINT_NAME, map_location="cpu", weights_only=False
    )
    assert latest_payload["extras"]["best_eval_score"] == 100.0
    assert best_payload["extras"]["best_eval_score"] == 100.0
    assert best_payload["progress"]["update"] == 1

    # Resume with a worse evaluation score: best checkpoint must NOT be overwritten.
    eval_score["value"] = 50
    run_ppo(
        model_factory=make_model,
        env_factory=make_env,
        contest_defaults=defaults,
        argv=[
            "--resume-dir",
            str(run_dir),
            "--total-steps",
            "16",
            "--no-wandb",
        ],
    )
    latest_after = torch.load(
        run_dir / "checkpoint_latest.pt", map_location="cpu", weights_only=False
    )
    best_after = torch.load(run_dir / BEST_CHECKPOINT_NAME, map_location="cpu", weights_only=False)
    assert latest_after["progress"]["update"] == 2
    assert latest_after["extras"]["best_eval_score"] == 100.0
    assert best_after["progress"]["update"] == 1
    assert best_after["extras"]["best_eval_score"] == 100.0


def test_run_ppo_adamw_resume_applies_overridden_lr(tmp_path: Path) -> None:
    def make_model(args: argparse.Namespace) -> MLPActorCritic:
        return MLPActorCritic(
            obs_dim=6,
            action_dim=4,
            channels=int(args.model_channels),
            blocks=int(args.model_blocks),
        )

    def make_env(
        num_envs: int, seed_start: int, seed_stride: int, _args: argparse.Namespace
    ) -> _DummyVecEnv:
        return _DummyVecEnv(num_envs, seed_start, seed_stride)

    defaults: dict[str, Any] = {
        "artifact_dir": tmp_path / "ppo",
        "model_channels": 16,
        "model_blocks": 1,
    }
    run_dir = run_ppo(
        model_factory=make_model,
        env_factory=make_env,
        contest_defaults=defaults,
        argv=[
            "--device",
            "cpu",
            "--no-compile",
            "--no-amp-bf16",
            "--optimizer",
            "adamw",
            "--lr",
            "0.001",
            "--num-envs",
            "2",
            "--rollout-steps",
            "4",
            "--total-steps",
            "8",
            "--minibatch-size",
            "4",
            "--no-eval-enabled",
            "--no-wandb",
        ],
    )

    run_ppo(
        model_factory=make_model,
        env_factory=make_env,
        contest_defaults=defaults,
        argv=[
            "--resume-dir",
            str(run_dir),
            "--lr",
            "0.0002",
            "--total-steps",
            "16",
            "--no-wandb",
        ],
    )
    resumed_payload = torch.load(
        run_dir / "checkpoint_latest.pt", map_location="cpu", weights_only=False
    )
    assert resumed_payload["config"]["lr"] == 0.0002
    assert all(group["lr"] == 0.0002 for group in resumed_payload["optimizer"]["param_groups"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_run_ppo_cuda_resume_restores_cuda_rng_state(tmp_path: Path) -> None:
    def make_model(args: argparse.Namespace) -> MLPActorCritic:
        return MLPActorCritic(
            obs_dim=6,
            action_dim=4,
            channels=int(args.model_channels),
            blocks=int(args.model_blocks),
        )

    def make_env(
        num_envs: int, seed_start: int, seed_stride: int, _args: argparse.Namespace
    ) -> _DummyVecEnv:
        return _DummyVecEnv(num_envs, seed_start, seed_stride)

    defaults: dict[str, Any] = {
        "artifact_dir": tmp_path / "ppo_cuda",
        "model_channels": 16,
        "model_blocks": 1,
    }
    run_dir = run_ppo(
        model_factory=make_model,
        env_factory=make_env,
        contest_defaults=defaults,
        argv=[
            "--device",
            "cuda",
            "--no-compile",
            "--num-envs",
            "2",
            "--rollout-steps",
            "4",
            "--total-steps",
            "8",
            "--minibatch-size",
            "4",
            "--no-eval-enabled",
            "--no-wandb",
        ],
    )
    resumed_dir = run_ppo(
        model_factory=make_model,
        env_factory=make_env,
        contest_defaults=defaults,
        argv=[
            "--resume-dir",
            str(run_dir),
            "--device",
            "cuda",
            "--no-compile",
            "--total-steps",
            "16",
            "--no-wandb",
        ],
    )
    assert resumed_dir == run_dir
