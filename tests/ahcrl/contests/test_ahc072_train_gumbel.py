"""Gumbel search, sparse distillation, replay ageing and checkpoint continuation."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ahcrl.contests.ahc072 import gumbel_search as search_module
from ahcrl.contests.ahc072 import train_gumbel
from ahcrl.contests.ahc072.encoder import ACTIONS_PER_SOURCE
from ahcrl.contests.ahc072.gumbel_search import (
    SearchNode,
    SearchOutput,
    backup,
    evaluate_nodes,
    gumbel_search,
    packed_policy_inputs,
)
from ahcrl.contests.ahc072.model import GRID_TOWER_ATTENTION_ARCHITECTURE, PPOModel
from ahcrl.contests.ahc072.train_gumbel import (
    ReplayBuffer,
    discounted_returns,
    frozen_reward_std,
    parse_args,
    train,
)
from ahcrl.contests.ahc072.train_ppo import DEFAULT_CONFIG as PPO_DEFAULT_CONFIG
from ahcrl.contests.ahc072.train_ppo import (
    RL_TOOLS_MANIFEST,
    ROOT,
    _policy_distributions,
    _PPOInferenceMethods,
)
from ahcrl.contests.ahc072.train_supervised import _action_mask
from ahcrl.envs import RustVecEnv, cargo_server_command
from ahcrl.training import FP32MasterWeights, TrainingSeedCursor


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def small_model() -> PPOModel:
    return PPOModel(
        architecture=GRID_TOWER_ATTENTION_ARCHITECTURE,
        channels=8,
        spatial_blocks=1,
        attention_blocks=1,
        attention_heads=2,
        history_length=2,
    )


def observations():
    floor = torch.ones(2, 20, 20, dtype=torch.uint8)
    nests = torch.zeros_like(floor)
    nests[:, 0, 0] = 1
    nests[:, 19, 19] = 2
    stacks = torch.zeros(2, 8, 20, 20, dtype=torch.uint8)
    stacks[:, 0, 3, 3] = 1
    stacks[:, :2, 5, 5] = 2
    floor[0, 4, 3] = 0
    return floor, nests, stacks, _action_mask(floor, stacks)


def test_packed_joint_probabilities_and_gradients_match_existing_heads():
    torch.manual_seed(72)
    model = small_model()
    reference = copy.deepcopy(model)
    obs = observations()
    history = torch.tensor([[-1, 3], [3, 4]])
    rows, actions, packed = model.joint_action_log_probs(*obs, history, action_chunk_size=7)
    expected = torch.empty_like(packed)
    for source in torch.unique(actions // ACTIONS_PER_SOURCE):
        logits = reference.policy_logits(*obs, source.expand(2), history)
        distributions = _policy_distributions(logits, obs[3], source.expand(2))
        selected = actions // ACTIONS_PER_SOURCE == source
        expected[selected] = (
            distributions[0].log_prob(source.expand(2))[rows[selected]]
            + distributions[1].logits[rows[selected], actions[selected] % ACTIONS_PER_SOURCE]
        )
    torch.testing.assert_close(packed, expected, rtol=1e-5, atol=1e-5)
    for row in range(2):
        assert packed[rows == row].exp().sum().item() == pytest.approx(1.0)
    weights = torch.rand_like(packed)
    (packed * weights).sum().backward()
    (expected * weights).sum().backward()
    for (name, parameter), (_, other) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        if parameter.grad is not None:
            assert other.grad is not None, name
            torch.testing.assert_close(parameter.grad, other.grad, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize("use_inference_wrapper", [False, True])
def test_compact_search_inference_matches_dense_joint_probabilities(use_inference_wrapper: bool):
    model = small_model().eval()
    obs = observations()
    # Cached observations may have zero-valued top colors: preserve mask-derived heights.
    obs[2][0, 1, 5, 5] = 0
    history = np.array([[-1, 3], [3, 4]], dtype=np.int64)
    with torch.inference_mode():
        rows, actions, logp = model.joint_action_log_probs(*obs, torch.from_numpy(history))
        values = model.value_predictions(*obs)
        compact, cpu_rows, cpu_actions, offsets = packed_policy_inputs(obs[3].numpy())
        np.testing.assert_array_equal(cpu_rows, rows.numpy())
        np.testing.assert_array_equal(cpu_actions, actions.numpy())
        assert offsets.tolist() == [0, int((rows == 0).sum()), len(rows)]
        assert compact.shape[1] < obs[3].shape[1] / 50
        timings: dict[str, float] = {}
        nodes = evaluate_nodes(
            model,
            dict(zip(search_module.OBSERVATION_KEYS, (item.numpy() for item in obs), strict=True)),
            history,
            np.array([10, 20]),
            np.array([False, False]),
            device=torch.device("cpu"),
            inference_batch_size=2,
            action_chunk_size=7,
            timings=timings,
            profile_search=True,
            inference=_PPOInferenceMethods(model, compile_model=False)
            if use_inference_wrapper
            else None,
        )
    for row, node in enumerate(nodes):
        np.testing.assert_array_equal(node.actions, actions[rows == row].numpy())
        np.testing.assert_allclose(node.logp, logp[rows == row].numpy(), atol=1e-6)
        assert node.value == pytest.approx(float(values[row]))
    assert timings["inference_batches"] == 1
    assert all(value >= 0 for value in timings.values())


def test_context_manager_cleanup_preserves_original_error(monkeypatch: pytest.MonkeyPatch):
    env = RustVecEnv(
        cargo_server_command(RL_TOOLS_MANIFEST),
        1,
        workers=1,
        seed_start=1,
        cwd=ROOT,
    )
    original_close = env.close

    def failed_close():
        raise RuntimeError("Rust env stdout closed")

    monkeypatch.setattr(env, "close", failed_close)
    try:
        with pytest.raises(KeyboardInterrupt), env:
            raise KeyboardInterrupt
        with pytest.raises(RuntimeError, match="stdout closed"), env:
            pass
    finally:
        original_close()


def test_discounted_returns_stop_at_terminal_and_bootstrap_boundary():
    result = discounted_returns(
        np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]),
        np.array([[False, True], [True, False], [False, False]]),
        np.array([8.0, 4.0]),
        0.5,
    )
    np.testing.assert_allclose(result, [[2.0, 10.0], [2.0, 36.0], [7.0, 32.0]])


def test_completed_q_and_backup_use_single_player_discount():
    root = SearchNode(0, np.array([10, 20, 30]), np.log([0.2, 0.3, 0.5]), 4.0, np.array([-1]))
    root.rewards[0] = 2.0
    backup([(root, 0)], 6.0, 0.5)
    np.testing.assert_allclose(root.completed_q(), [5.0, 4.5, 4.5])
    policy = root.improved_policy(0.1, 50.0)
    assert policy.sum() == pytest.approx(1.0)
    assert policy[0] > 0.2
    root.rewards[1] = -1.0
    backup([(root, 1)], 0.0, 0.99)
    assert root.sums[1] == -1.0


def shard(value: int) -> dict[str, torch.Tensor]:
    floor, nests, stacks, mask = observations()
    ids = [torch.nonzero(row).flatten() for row in mask]
    return {
        "floor": floor,
        "nests": nests,
        "stacks": stacks,
        "history": torch.full((2, 2), value, dtype=torch.long),
        "returns": torch.full((2,), float(value)),
        "offsets": torch.tensor([0, len(ids[0]), len(ids[0]) + len(ids[1])]),
        "legal_actions": torch.cat(ids).to(torch.uint16),
        "policies": torch.cat([torch.full((len(row),), 1 / len(row)) for row in ids]),
    }


def test_replay_keeps_ten_rounds_and_restores_packed_targets():
    buffer = ReplayBuffer(10)
    for value in range(11):
        buffer.append(shard(value))
    assert len(buffer.rounds) == 10
    assert len(buffer) == 20
    batch = buffer.batch(np.array([19, 0, 8]))
    torch.testing.assert_close(batch["returns"], torch.tensor([10.0, 1.0, 5.0]))
    restored = ReplayBuffer.from_state(buffer.state_dict())
    for key, value in batch.items():
        torch.testing.assert_close(value, restored.batch(np.array([19, 0, 8]))[key])
    assert batch["legal_actions"].numel() == batch["action_mask"].sum()


@pytest.fixture
def ppo_checkpoint(tmp_path: Path) -> Path:
    model = small_model()
    config = dict(PPO_DEFAULT_CONFIG)
    config.update(
        model_architecture=GRID_TOWER_ATTENTION_ARCHITECTURE,
        model_channels=8,
        model_blocks=1,
        model_attention_blocks=1,
        model_attention_heads=2,
        model_history_length=2,
        max_operations=2,
        optimizer="adamw",
        gamma=0.99,
    )
    path = tmp_path / "ppo.pt"
    torch.save(
        {
            "format_version": 1,
            "config": config,
            "model": model.state_dict(),
            "progress": {"global_step": 100, "update": 2},
            "extras": {
                "master_weights": FP32MasterWeights(model).state_dict(),
                "reward_scaler": {"count": 100, "m2": 400.0, "epsilon": 1e-8},
                "seed_cursor": {
                    "version": 1,
                    "seed_start": 0,
                    "seed_stride": 1,
                    "next_seed_start": 1000,
                },
            },
        },
        path,
    )
    return path


def test_ppo_config_is_inherited_and_model_overrides_are_rejected(ppo_checkpoint: Path):
    args = parse_args(["--init-checkpoint", str(ppo_checkpoint), "--lr", "0.001"])
    assert args.num_simulations == 16
    assert args.max_num_considered_actions == 8
    assert args.replay_rounds == 10
    assert args.model_history_length == 2
    assert args.max_operations == 2
    assert not args.modula_initialize
    assert frozen_reward_std(torch.load(ppo_checkpoint, weights_only=False)) == 2.0
    with pytest.raises(ValueError, match="model configuration"):
        parse_args(
            ["--init-checkpoint", str(ppo_checkpoint), "--lr", "0.001", "--model-channels", "16"]
        )
    with pytest.raises(ValueError, match="seed configuration"):
        parse_args(
            ["--init-checkpoint", str(ppo_checkpoint), "--lr", "0.001", "--seed-start", "10"]
        )
    with pytest.raises(ValueError, match="simulation budget"):
        parse_args(
            ["--init-checkpoint", str(ppo_checkpoint), "--lr", "0.001", "--num-simulations", "4"]
        )


@pytest.mark.parametrize("max_operations", [1, 4])
def test_batched_search_does_not_modify_real_environment(max_operations: int):
    with RustVecEnv(
        cargo_server_command(RL_TOOLS_MANIFEST),
        2,
        config={"max_operations": max_operations},
        workers=1,
        seed_start=1,
        cwd=ROOT,
    ) as env:
        before = {key: value.copy() for key, value in env.obs.items()}
        model = small_model().eval()
        result = gumbel_search(
            model,
            env,
            np.full((2, 2), -1, np.int64),
            rng=np.random.default_rng(1),
            device=torch.device("cpu"),
        )
        assert result.metrics["simulations"] == 32
        assert result.metrics["waves"] == 4
        assert result.metrics["max_leaf_batch"] == 16
        assert result.metrics["depth_max"] >= (1 if max_operations == 1 else 2)
        assert result.metrics["timing/search/inference_seconds"] > 0
        assert result.metrics["timing/search/env_expand_seconds"] > 0
        for key, value in before.items():
            np.testing.assert_array_equal(env.obs[key], value)
        for row, (action, legal, weights) in enumerate(
            zip(result.actions, result.legal_actions, result.policies, strict=True)
        ):
            assert before["action_mask"][row, action]
            np.testing.assert_array_equal(legal, np.flatnonzero(before["action_mask"][row]))
            assert weights.sum() == pytest.approx(1.0)
        assert env.step(result.actions).done.all() == (max_operations == 1)


def test_fork_batch_matches_regular_step_and_preserves_history():
    with RustVecEnv(
        cargo_server_command(RL_TOOLS_MANIFEST),
        1,
        config={"max_operations": 4},
        workers=1,
        seed_start=1,
        cwd=ROOT,
    ) as env:
        action = int(np.flatnonzero(env.obs["action_mask"][0])[0])
        before = env.visualizer_data()
        roots = env.begin_search()
        handles, expanded = env.search_expand(np.repeat(roots, 2), np.array([action, action]))
        assert len(handles) == 2
        _, unpacked = env.search_expand(
            np.repeat(roots, 2),
            np.array([action, action]),
            packed=False,
        )
        for key, value in expanded.obs.items():
            np.testing.assert_array_equal(value, unpacked.obs[key])
        np.testing.assert_array_equal(expanded.reward, unpacked.reward)
        np.testing.assert_array_equal(expanded.done, unpacked.done)
        assert env.visualizer_data() == before
        with pytest.raises(RuntimeError, match="invalid search parent"):
            env.search_expand(np.array([99999]), np.array([action]))
        env.end_search()
        real = env.step(np.array([action]))
        for key in real.obs:
            np.testing.assert_array_equal(real.obs[key][0], expanded.obs[key][0])
        assert real.reward[0] == expanded.reward[0]
        assert real.score[0] == expanded.score[0]
        assert env.visualizer_data()[0][1].count("\n") == 1


def test_cleanup_error_does_not_hide_keyboard_interrupt(monkeypatch: pytest.MonkeyPatch):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    def exited():
        raise RuntimeError("Rust env stdout closed")

    with RustVecEnv(
        cargo_server_command(RL_TOOLS_MANIFEST),
        1,
        workers=1,
        seed_start=1,
        cwd=ROOT,
    ) as env:
        monkeypatch.setattr(search_module, "evaluate_nodes", interrupted)
        monkeypatch.setattr(env, "end_search", exited)
        with pytest.raises(KeyboardInterrupt):
            gumbel_search(
                small_model(),
                env,
                np.full((1, 2), -1, dtype=np.int64),
                rng=np.random.default_rng(1),
                device=torch.device("cpu"),
            )


@pytest.mark.parametrize("rollout_steps", [1, 2])
def test_collection_score_statistics_only_include_terminated_episodes(
    monkeypatch: pytest.MonkeyPatch, rollout_steps: int
):
    def pick_legal_action(model, env, histories, **kwargs):
        legal = [np.flatnonzero(mask) for mask in env.obs["action_mask"]]
        return SearchOutput(
            actions=np.array([ids[0] for ids in legal], dtype=np.uint32),
            legal_actions=legal,
            policies=[np.full(len(ids), 1 / len(ids), dtype=np.float32) for ids in legal],
            metrics={"depth_mean": 0.0},
        )

    monkeypatch.setattr(train_gumbel, "gumbel_search", pick_legal_action)
    config = dict(train_gumbel.DEFAULT_CONFIG, rollout_steps=rollout_steps)
    with RustVecEnv(
        cargo_server_command(RL_TOOLS_MANIFEST),
        2,
        config={"max_operations": 2},
        workers=1,
        seed_start=1,
        cwd=ROOT,
    ) as env:
        original_step = env.step
        scripted_scores = iter([np.array([1_000_000, 2_000_000]), np.array([10, 30])])

        def step(actions):
            result = original_step(actions)
            result.score = next(scripted_scores)
            return result

        monkeypatch.setattr(env, "step", step)
        _, metrics = train_gumbel.collect_round(
            small_model(),
            env,
            np.full((2, 2), -1, dtype=np.int64),
            TrainingSeedCursor(100),
            np.random.default_rng(1),
            config,
            torch.device("cpu"),
            1.0,
        )
    episode_metrics = {key: value for key, value in metrics.items() if key.startswith("episode/")}
    if rollout_steps == 1:
        assert episode_metrics == {"episode/completed_count": 0}
    else:
        assert episode_metrics == {
            "episode/completed_count": 2,
            "episode/score_mean": 20.0,
            "episode/score_min": 10.0,
            "episode/score_max": 30.0,
            "episode/score_std": 10.0,
        }


def test_two_collection_learning_rounds_and_resume(
    ppo_checkpoint: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    argv = [
        "--lr",
        "0.001",
        "--init-checkpoint",
        str(ppo_checkpoint),
        "--total-rounds",
        "2",
        "--num-envs",
        "2",
        "--rollout-steps",
        "2",
        "--num-simulations",
        "16",
        "--max-num-considered-actions",
        "8",
        "--inference-batch-size",
        "3",
        "--minibatch-size",
        "8",
        "--gradient-accumulation-steps",
        "2",
        "--artifact-dir",
        str(tmp_path / "runs"),
        "--device",
        "cpu",
        "--no-wandb-enabled",
    ]
    run_dir = train(parse_args(argv))
    metrics_records = [
        json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()
    ]
    for record in metrics_records:
        assert record["episode/completed_count"] == 2
        assert (
            record["episode/score_min"]
            <= record["episode/score_mean"]
            <= record["episode/score_max"]
        )
        assert record["episode/score_std"] >= 0
        assert "search/episode/score_mean" not in record
    output = capsys.readouterr().out
    assert "episodes=2" in output
    assert "score_mean=" in output and "score_min=" in output and "score_max=" in output
    payload = torch.load(run_dir / "checkpoint_latest.pt", weights_only=False)
    assert payload["progress"] == {"global_step": 8, "update": 2}
    state = payload["extras"]["gumbel"]
    assert len(state["replay"]["rounds"]) == 2
    assert state["reward_std"] == 2.0
    assert state["source_ppo"]["progress"]["global_step"] == 100
    assert state["optimizer_updates"] == 2
    original = torch.load(ppo_checkpoint, weights_only=False)
    assert any(
        not torch.equal(payload["model"][key], original["model"][key]) for key in payload["model"]
    )
    resumed = train(parse_args(["--resume-dir", str(run_dir), "--total-rounds", "3"]))
    assert resumed != run_dir
    final = torch.load(resumed / "checkpoint_latest.pt", weights_only=False)
    assert final["progress"] == {"global_step": 12, "update": 3}
    final_state = final["extras"]["gumbel"]
    assert len(final_state["replay"]["rounds"]) == 3
    assert final_state["optimizer_updates"] == 4
    for key, value in state["replay"]["rounds"][0].items():
        torch.testing.assert_close(value, final_state["replay"]["rounds"][0][key])
    assert (
        final["extras"]["seed_cursor"]["next_seed_start"]
        > payload["extras"]["seed_cursor"]["next_seed_start"]
    )
    assert (
        torch.load(run_dir / "checkpoint_latest.pt", weights_only=False)["progress"]
        == payload["progress"]
    )


def test_gumbel_initialization_requires_explicit_lr_and_ignores_checkpoint_decay(
    ppo_checkpoint: Path,
):
    payload = torch.load(ppo_checkpoint, weights_only=False)
    payload["config"].update(lr=0.3, weight_decay=0.1)
    torch.save(payload, ppo_checkpoint)
    with pytest.raises(ValueError, match="explicit lr"):
        parse_args(["--init-checkpoint", str(ppo_checkpoint)])
    args = parse_args(["--init-checkpoint", str(ppo_checkpoint), "--lr", "0.001"])
    assert args.lr == 0.001
    assert args.weight_decay == 0
    configured = parse_args(
        [
            "--init-checkpoint",
            str(ppo_checkpoint),
            "--config",
            "contests/ahc-072/configs/gumbel_train.toml",
        ]
    )
    assert configured.lr == 0.00019193213
    assert configured.weight_decay == 0
