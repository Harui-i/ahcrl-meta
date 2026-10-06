import argparse
import copy
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from ahcrl.contests.ahc072.encoder import ACTION_COUNT, ACTIONS_PER_SOURCE
from ahcrl.contests.ahc072.model import (
    GRID_TOWER_ATTENTION_ARCHITECTURE,
    TOWER_ATTENTION_ARCHITECTURE,
    PPOModel,
)
from ahcrl.contests.ahc072.train_supervised import (
    MAGIC,
    PolicyDataset,
    PolicyNetwork,
    TeacherDataset,
    _action_mask,
    _build_auxiliary_targets,
    _loss_and_accuracy,
    _run_batch,
    _split_episodes,
    load_policy_checkpoint,
    parse_args,
)
from ahcrl.contests.ahc072.train_supervised import main as supervised_main


def _write_dataset(
    path: Path, actions: tuple[int, ...] = (3,), seeds: tuple[int, ...] = (11, 12)
) -> None:
    floor = np.zeros((20, 20), dtype=np.uint8)
    floor[:12, :12] = 1
    nests = np.zeros((20, 20), dtype=np.uint8)
    nests[0, 1] = 1
    nests[1, 0] = 2
    nests[1, 1] = 3
    nests[1, 2] = 4
    stacks = np.zeros((8, 20, 20), dtype=np.uint8)
    stacks[0, 0, 0] = 1
    with path.open("wb") as file:
        file.write(MAGIC + struct.pack("<Q", len(seeds)))
        for seed in seeds:
            file.write(struct.pack("<QBB", seed, 12, 4))
            file.write(floor.tobytes() + nests.tobytes())
            file.write(struct.pack("<I", len(actions)))
            for action in actions:
                file.write(stacks.tobytes())
                file.write(struct.pack("<I", action))


def test_dataset_round_trip_and_seed_split(tmp_path: Path) -> None:
    path = tmp_path / "teacher.bin"
    _write_dataset(path)
    dataset = TeacherDataset(path)
    try:
        assert len(dataset) == 2
        floor, nests, stacks, action = dataset[1]
        assert floor[0, 0] == 1
        assert nests[0, 1] == 1
        assert stacks[0, 0, 0] == 1
        assert action.item() == 3
        training, validation = _split_episodes(2, 0.5, 0)
        assert set(training).isdisjoint(validation)
        assert sorted(training + validation) == [0, 1]
        view = TeacherDataset(path, validation)
        try:
            assert len(view) == 1
        finally:
            view.close()
    finally:
        dataset.close()


def test_teacher_action_history_resets_at_episode_boundaries(tmp_path: Path) -> None:
    path = tmp_path / "teacher.bin"
    _write_dataset(path, actions=(3, 7, 11))
    dataset = TeacherDataset(path)
    try:
        assert dataset.action_history(0, 3).tolist() == [-1, -1, -1]
        assert dataset.action_history(1, 3).tolist() == [3, -1, -1]
        assert dataset.action_history(2, 3).tolist() == [7, 3, -1]
        assert dataset.action_history(3, 3).tolist() == [-1, -1, -1]
    finally:
        dataset.close()


def test_mask_and_action_encoding_match_official_rules(tmp_path: Path) -> None:
    path = tmp_path / "teacher.bin"
    _write_dataset(path)
    dataset = TeacherDataset(path)
    try:
        floor, nests, stacks, action = dataset[0]
        mask = _action_mask(floor[None], stacks[None])
        assert mask.shape == (1, ACTION_COUNT)
        assert mask[0, action]
        assert not mask[0, 0]  # Jumping up leaves the board.
        assert not mask[0, ACTIONS_PER_SOURCE]  # Empty source.
        assert action.item() // ACTIONS_PER_SOURCE == 0
    finally:
        dataset.close()


def test_auxiliary_targets_mask_padding_empty_towers_and_absent_colors(tmp_path: Path) -> None:
    path = tmp_path / "teacher.bin"
    _write_dataset(path)
    dataset = TeacherDataset(path)
    try:
        batch = tuple(value[None] for value in PolicyDataset(dataset)[0])
        targets = _build_auxiliary_targets(batch)
        assert targets["terrain"].shape == (1, 400)
        assert targets["terrain"][0, 12] == -100  # outside the 12x12 board
        assert targets["terrain"][0, 0] == 1  # slime-free floor remains floor
        assert targets["height"][0, 0] == 1
        assert targets["height"][0, 1] == 0
        assert targets["top"][0, 0] == 0
        assert targets["bottom"][0, 0] == 0
        counts = targets["color_count"].reshape(1, 400, 12)
        assert counts[0, 0, 0] == 1
        assert counts[0, 0, 3] == 0
        assert counts[0, 0, 4] == -100  # K=4 excludes color id 5 and above
        assert counts[0, 12, 0] == -100
    finally:
        dataset.close()


def test_loss_and_checkpoint_load(tmp_path: Path) -> None:
    path = tmp_path / "teacher.bin"
    _write_dataset(path)
    dataset = TeacherDataset(path)
    try:
        model = PolicyNetwork(8, 1)
        batch = tuple(value[None] for value in PolicyDataset(dataset)[0])
        loss, source_accuracy, action_accuracy, joint_accuracy, losses = _loss_and_accuracy(
            model, batch, torch.device("cpu"), 1.0
        )
        assert torch.isfinite(loss)
        assert 0 <= source_accuracy <= 1
        assert 0 <= action_accuracy <= 1
        assert 0 <= joint_accuracy <= 1
        assert set(losses) == {
            "imitation_loss",
            "auxiliary_loss",
            "terrain",
            "height",
            "top",
            "bottom",
            "color_count",
        }
        loss.backward()
        assert model.policy.auxiliary_heads["terrain"].weight.grad is not None
        checkpoint = tmp_path / "policy_best.pt"
        torch.save(
            {
                "format": "ahc072_supervised_policy_v1",
                "model_channels": 8,
                "model_blocks": 1,
                "policy": {
                    key: value
                    for key, value in model.policy.state_dict().items()
                    if not key.startswith("auxiliary_heads.")
                },
            },
            checkpoint,
        )
        ppo = PPOModel(channels=8, spatial_blocks=1)
        load_policy_checkpoint(
            checkpoint, model=ppo, device=torch.device("cpu"), model_channels=8, model_blocks=1
        )
        for name, value in model.policy.state_dict().items():
            if name.startswith("auxiliary_heads."):
                continue
            assert torch.equal(ppo.policy.state_dict()[name], value)
        with pytest.raises(ValueError, match="shape"):
            load_policy_checkpoint(
                checkpoint, model=ppo, device=torch.device("cpu"), model_channels=16, model_blocks=1
            )
    finally:
        dataset.close()


def test_supervised_config() -> None:
    args = parse_args(["--config", "contests/ahc-072/configs/supervised_train.toml"])
    assert args.model_channels == 64
    assert args.model_blocks == 2
    assert args.optimizer == "modula"
    assert args.auxiliary_tasks == ["terrain", "height", "top", "bottom", "color_count"]
    assert args.auxiliary_loss_weight == 1.0


def test_tower_attention_supervised_config_and_checkpoint(tmp_path: Path) -> None:
    args = parse_args(["--config", "contests/ahc-072/configs/supervised_transformer.toml"])
    assert args.model_architecture == TOWER_ATTENTION_ARCHITECTURE
    assert args.optimizer == "modula"
    model = PolicyNetwork(
        8,
        1,
        architecture=TOWER_ATTENTION_ARCHITECTURE,
        attention_blocks=1,
        attention_heads=2,
    )
    checkpoint = tmp_path / "policy_best.pt"
    torch.save(
        {
            "format": "ahc072_supervised_policy_v3",
            "model_architecture": TOWER_ATTENTION_ARCHITECTURE,
            "model_channels": 8,
            "model_blocks": 1,
            "model_attention_blocks": 1,
            "model_attention_heads": 2,
            "policy": {
                key: value
                for key, value in model.policy.state_dict().items()
                if not key.startswith("auxiliary_heads.")
            },
        },
        checkpoint,
    )
    ppo = PPOModel(
        architecture=TOWER_ATTENTION_ARCHITECTURE,
        channels=8,
        spatial_blocks=1,
        attention_blocks=1,
        attention_heads=2,
    )
    load_policy_checkpoint(
        checkpoint,
        model=ppo,
        device=torch.device("cpu"),
        model_channels=8,
        model_blocks=1,
        model_architecture=TOWER_ATTENTION_ARCHITECTURE,
        model_attention_blocks=1,
        model_attention_heads=2,
    )
    for name, value in model.policy.state_dict().items():
        if name.startswith("auxiliary_heads."):
            continue
        assert torch.equal(ppo.policy.state_dict()[name], value)
    with pytest.raises(ValueError, match="attention shape"):
        load_policy_checkpoint(
            checkpoint,
            model=ppo,
            device=torch.device("cpu"),
            model_channels=8,
            model_blocks=1,
            model_architecture=TOWER_ATTENTION_ARCHITECTURE,
            model_attention_blocks=2,
            model_attention_heads=2,
        )


def test_grid_tower_attention_supervised_config() -> None:
    args = parse_args(["--config", "contests/ahc-072/configs/supervised_grid_attention.toml"])
    assert args.model_architecture == GRID_TOWER_ATTENTION_ARCHITECTURE
    model = PolicyNetwork(
        8,
        1,
        architecture=args.model_architecture,
        attention_blocks=1,
        attention_heads=2,
    )
    assert model.policy.all_cells


def test_grid_tower_attention_history_supervised_config() -> None:
    args = parse_args(
        [
            "--model-architecture",
            GRID_TOWER_ATTENTION_ARCHITECTURE,
            "--model-history-length",
            "8",
        ]
    )
    assert args.model_history_length == 8


def test_history_checkpoint_restores_policy_and_auxiliary_heads(tmp_path: Path) -> None:
    kwargs = {
        "architecture": GRID_TOWER_ATTENTION_ARCHITECTURE,
        "attention_blocks": 1,
        "attention_heads": 2,
        "history_length": 8,
    }
    trained = PolicyNetwork(8, 1, **kwargs)
    checkpoint = tmp_path / "policy_step_5000.pt"
    torch.save(
        {
            "format": "ahc072_supervised_policy_v3",
            "model_architecture": GRID_TOWER_ATTENTION_ARCHITECTURE,
            "model_channels": 8,
            "model_blocks": 1,
            "model_attention_blocks": 1,
            "model_attention_heads": 2,
            "model_history_length": 8,
            "policy": {
                key: value
                for key, value in trained.policy.state_dict().items()
                if not key.startswith("auxiliary_heads.")
            },
            "auxiliary_heads": trained.policy.auxiliary_heads.state_dict(),
        },
        checkpoint,
    )
    resumed = PolicyNetwork(8, 1, **kwargs)
    load_policy_checkpoint(
        checkpoint,
        model=resumed,
        device=torch.device("cpu"),
        model_channels=8,
        model_blocks=1,
        model_architecture=GRID_TOWER_ATTENTION_ARCHITECTURE,
        model_attention_blocks=1,
        model_attention_heads=2,
        model_history_length=8,
    )
    for key, value in trained.policy.state_dict().items():
        assert torch.equal(resumed.policy.state_dict()[key], value)


def test_supervised_step_limit_config() -> None:
    args = parse_args(["--initial-step", "2258", "--max-steps", "5000"])
    assert args.initial_step == 2258
    assert args.max_steps == 5000


def test_short_tower_attention_supervised_training(tmp_path: Path, monkeypatch) -> None:
    dataset_path = tmp_path / "teacher.bin"
    _write_dataset(dataset_path)
    config_path = tmp_path / "supervised_transformer.toml"
    config_path.write_text(
        "[training]\n"
        f'dataset = "{dataset_path}"\n'
        f'artifact_dir = "{tmp_path / "runs"}"\n'
        'epochs = 1\nbatch_size = 1\noptimizer = "modula"\nlr = 0.1\n'
        "[model]\n"
        f'architecture = "{TOWER_ATTENTION_ARCHITECTURE}"\n'
        "channels = 8\nblocks = 1\nattention_blocks = 1\nattention_heads = 2\n"
        "[evaluation]\nenabled = false\n"
        "[wandb]\nenabled = false\n"
    )
    monkeypatch.setattr(sys, "argv", ["train_supervised", "--config", str(config_path)])
    supervised_main()
    assert len(list((tmp_path / "runs").glob("*/checkpoints/policy_best.pt"))) == 1


@pytest.mark.parametrize(
    "architecture",
    [
        GRID_TOWER_ATTENTION_ARCHITECTURE,
        "cell_stack_sequence_v7_suffix_dot",
        "cell_stack_sequence_v8_suffix_dot_local_fusion",
        "cell_stack_sequence_v9_suffix_goal_relative",
        "cell_stack_sequence_v10_suffix_goal_bfs",
        "cell_stack_sequence_v11_candidate_motion",
        "cell_stack_sequence_v12_candidate_motion_nest",
        "cell_stack_sequence_v13_candidate_motion_distance",
        "cell_stack_sequence_v14_candidate_motion_distance_nest",
        "cell_stack_sequence_v15_candidate_motion_distance_returns",
    ],
)
def test_short_grid_tower_attention_supervised_training(
    tmp_path: Path, monkeypatch, architecture: str
) -> None:
    dataset_path = tmp_path / "teacher.bin"
    _write_dataset(dataset_path)
    config_path = tmp_path / "supervised_grid_attention.toml"
    config_path.write_text(
        "[training]\n"
        f'dataset = "{dataset_path}"\n'
        f'artifact_dir = "{tmp_path / "runs"}"\n'
        'epochs = 1\nbatch_size = 1\noptimizer = "adamw"\nlr = 0.001\n'
        "[model]\n"
        f'architecture = "{architecture}"\n'
        "channels = 8\nblocks = 1\nattention_blocks = 1\nattention_heads = 2\n"
        "[evaluation]\nenabled = false\n"
        "[wandb]\nenabled = false\n"
    )
    monkeypatch.setattr(sys, "argv", ["train_supervised", "--config", str(config_path)])
    supervised_main()
    assert len(list((tmp_path / "runs").glob("*/checkpoints/policy_best.pt"))) == 1


def test_short_supervised_training_saves_policy(tmp_path: Path, monkeypatch) -> None:
    dataset_path = tmp_path / "teacher.bin"
    _write_dataset(dataset_path)
    config_path = tmp_path / "supervised.toml"
    config_path.write_text(
        "[training]\n"
        f'dataset = "{dataset_path}"\n'
        f'artifact_dir = "{tmp_path / "runs"}"\n'
        'epochs = 1\nbatch_size = 1\noptimizer = "adamw"\nlr = 0.001\n'
        "[model]\nchannels = 8\nblocks = 1\n"
        "[evaluation]\nenabled = false\n"
        "[wandb]\nenabled = false\n"
    )
    monkeypatch.setattr(sys, "argv", ["train_supervised", "--config", str(config_path)])
    supervised_main()
    assert len(list((tmp_path / "runs").glob("*/checkpoints/policy_best.pt"))) == 1


def test_history_1024_config_and_default_evaluation_limit() -> None:
    args = parse_args(
        ["--config", "contests/ahc-072/configs/supervised_grid_attention_history_1024.toml"]
    )
    assert args.eval_max_operations == 1024
    assert args.model_history_length == 8
    assert args.max_steps == 10000
    assert args.auxiliary_tasks == ["terrain", "height", "top", "bottom", "color_count"]
    assert parse_args([]).eval_max_operations == 1024


def test_grouped_split_reuse_and_eval_exclusion(tmp_path: Path) -> None:
    from ahcrl.contests.ahc072.supervised_split import prepare_split

    path = tmp_path / "teacher.bin"
    _write_dataset(path, seeds=(0, 11, 11, 12, 13))
    data = TeacherDataset(path)
    options: dict[str, Any] = dict(fraction=0.3, seed=72, excluded_seeds={0})
    try:
        split = prepare_split(data, path, **options)
        assert split["excluded"] == [0]
        assert set(split["summary"]["train"]["seeds"]).isdisjoint(
            split["summary"]["validation"]["seeds"]
        )
        assert prepare_split(data, path, **options) == split
        manifest = tmp_path / "split.json"
        manifest.write_text(json.dumps(split))
        assert prepare_split(data, path, manifest_path=manifest, **options) == split
        with pytest.raises(ValueError, match="mismatch"):
            prepare_split(
                data, path, fraction=0.3, seed=73, excluded_seeds={0}, manifest_path=manifest
            )
        split["train"].append(split["validation"][0])
        manifest.write_text(json.dumps(split))
        with pytest.raises(ValueError, match="exactly once"):
            prepare_split(data, path, manifest_path=manifest, **options)
        split = prepare_split(data, path, **options)
        split["dataset"]["bytes"] += 1
        manifest.write_text(json.dumps(split))
        with pytest.raises(ValueError, match="mismatch"):
            prepare_split(data, path, manifest_path=manifest, **options)
        with pytest.raises(ValueError, match="two non-excluded"):
            prepare_split(data, path, fraction=0.3, seed=72, excluded_seeds={0, 11, 12})
    finally:
        data.close()


def test_loss_best_and_score_best_are_selected_independently(tmp_path: Path, monkeypatch) -> None:
    from ahcrl.contests.ahc072 import train_ppo, train_supervised
    from ahcrl.training import FixedSeedEvaluation

    path = tmp_path / "teacher.bin"
    _write_dataset(path, seeds=(111, 112))
    validation_losses = iter((3.0, 2.0, 1.0))
    evaluation_scores = iter((20.0, 10.0, 10.0))

    def fake_loss(model, batch, device, auxiliary_loss_weight):
        loss = next(model.parameters()).sum() * 0
        loss = loss + (1.0 if model.training else next(validation_losses))
        zero = loss.detach() * 0
        return loss, zero, zero, zero, {"imitation_loss": loss, "auxiliary_loss": zero}

    def fake_eval(model, args, device):
        score = next(evaluation_scores)
        return {"eval/score_mean": score}, FixedSeedEvaluation(((0, int(score)),), 0.0)

    monkeypatch.setattr(train_supervised, "_loss_and_accuracy", fake_loss)
    monkeypatch.setattr(train_ppo, "evaluate_policy", fake_eval)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_supervised",
            "--dataset",
            str(path),
            "--artifact-dir",
            str(tmp_path / "runs"),
            "--epochs",
            "3",
            "--batch-size",
            "1",
            "--validation-interval-steps",
            "1",
            "--model-channels",
            "8",
            "--model-blocks",
            "1",
            "--optimizer",
            "adamw",
            "--device",
            "cpu",
            "--no-wandb",
        ],
    )
    supervised_main()
    run = next((tmp_path / "runs").iterdir())
    loss_best = torch.load(run / "checkpoints/policy_best.pt", weights_only=False)
    score_best = torch.load(run / "checkpoints/policy_best_score.pt", weights_only=False)
    assert loss_best["optimizer_step"] == 3
    assert score_best["optimizer_step"] == 2
    assert loss_best["selection_metric"] == "validation/loss"
    assert score_best["selection_value"] == 10.0
    assert score_best["evaluation"]["eval_seed_num"] == 100
    assert loss_best["split_id"] == json.loads((run / "split.json").read_text())["id"]
    assert len(list((run / "checkpoints").glob("policy_step_*.pt"))) == 3


@pytest.mark.parametrize(
    "label,channels,blocks,attention",
    [
        ("b0", 64, 2, 2),
        ("w1", 96, 2, 2),
        ("w2", 128, 2, 2),
        ("c1", 64, 4, 2),
        ("a1", 64, 2, 4),
    ],
)
def test_bc_and_ppo_experiment_configs_match(label, channels, blocks, attention) -> None:
    from ahcrl.contests.ahc072.train_ppo import parse_args as ppo_args

    bc = parse_args(["--config", f"contests/ahc-072/configs/supervised_bc_{label}_4096.toml"])
    ppo = ppo_args(
        [
            "--config",
            f"contests/ahc-072/configs/ppo_bc_{label}_4096.toml",
            "--init-checkpoint",
            "policy_best_score.pt",
        ]
    )
    for args in (bc, ppo):
        assert (args.model_channels, args.model_blocks, args.model_attention_blocks) == (
            channels,
            blocks,
            attention,
        )
        assert args.model_attention_heads == 4 and args.model_history_length == 8
        assert args.eval_max_operations == 4096 and args.eval_temperature == 1.0
        assert args.eval_seed_num == 100 and args.eval_seed_start == 0
    assert bc.batch_size == 1024 and bc.max_steps == 10000
    assert bc.gradient_accumulation_steps == (1 if label == "b0" else 4)
    assert bc.precision == ("fp32" if label == "b0" else "bf16")
    assert bc.split_seed == bc.data_seed == 0 and bc.exclude_eval_seeds
    assert ppo.critic_warmup_updates == 8 and ppo.total_steps == 50_000_000


def test_eval_disabled_does_not_save_score_best(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "teacher.bin"
    _write_dataset(path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_supervised",
            "--dataset",
            str(path),
            "--artifact-dir",
            str(tmp_path / "runs"),
            "--epochs",
            "1",
            "--batch-size",
            "1",
            "--model-channels",
            "8",
            "--model-blocks",
            "1",
            "--optimizer",
            "adamw",
            "--device",
            "cpu",
            "--no-eval-enabled",
            "--no-wandb",
        ],
    )
    supervised_main()
    run = next((tmp_path / "runs").iterdir())
    assert (run / "checkpoints/policy_best.pt").is_file()
    assert not (run / "checkpoints/policy_best_score.pt").exists()
    assert json.loads((run / "split.json").read_text())["excluded"] == []


def test_initialization_seed_does_not_change_split_or_data_order(
    tmp_path: Path, monkeypatch
) -> None:
    from ahcrl.contests.ahc072 import train_supervised

    path = tmp_path / "teacher.bin"
    _write_dataset(path, actions=(1, 3, 1, 3, 3, 1), seeds=(111, 112))
    orders = [[], []]
    initial_weights = []
    current = 0

    def capture_loss(model, batch, device, auxiliary_loss_weight):
        parameter = next(model.parameters())
        if model.training:
            if not orders[current]:
                initial_weights.append(parameter.detach().clone())
            orders[current].append(batch[3].item())
        loss = parameter.sum() * 0
        zero = loss.detach()
        return loss, zero, zero, zero, {"imitation_loss": loss, "auxiliary_loss": zero}

    monkeypatch.setattr(train_supervised, "_loss_and_accuracy", capture_loss)
    split_ids = []
    for current in range(2):
        artifact = tmp_path / f"runs{current}"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train_supervised",
                "--dataset",
                str(path),
                "--artifact-dir",
                str(artifact),
                "--epochs",
                "1",
                "--batch-size",
                "1",
                "--model-channels",
                "8",
                "--model-blocks",
                "1",
                "--optimizer",
                "adamw",
                "--device",
                "cpu",
                "--no-eval-enabled",
                "--no-wandb",
                "--seed",
                str(current),
            ],
        )
        supervised_main()
        run = next(artifact.iterdir())
        split_ids.append(json.loads((run / "split.json").read_text())["id"])
    assert orders[0] == orders[1] and len(orders[0]) == 6
    assert split_ids[0] == split_ids[1]
    assert not torch.equal(*initial_weights)


@pytest.mark.parametrize("size", [2, 5])
def test_accumulation_matches_full_batch_gradients(tmp_path: Path, size: int) -> None:
    path = tmp_path / "teacher.bin"
    _write_dataset(path)
    data = TeacherDataset(path)
    try:
        sample = PolicyDataset(data)[0]
        batch = tuple(torch.stack([value] * size) for value in sample)
        # Unequal board sizes, color counts and occupied cells exercise aux denominators.
        batch[4][-1] = 13
        batch[5][-1] = 5
        batch[2][-1, 0, 2, 2] = 2
        model = PolicyNetwork(8, 1)
        accumulated = copy.deepcopy(model)
        loss, *accuracies, metrics = _loss_and_accuracy(model, batch, torch.device("cpu"))
        loss.backward()
        args = argparse.Namespace(
            gradient_accumulation_steps=4, precision="fp32", auxiliary_loss_weight=1.0
        )
        actual_loss, *actual_accuracies, actual_metrics = _run_batch(
            accumulated, batch, torch.device("cpu"), args, backward=True
        )
        torch.testing.assert_close(actual_loss, loss)
        for actual, expected in zip(actual_accuracies, accuracies, strict=True):
            torch.testing.assert_close(actual, expected)
        for key, expected in metrics.items():
            torch.testing.assert_close(actual_metrics[key], expected)
        for expected, actual in zip(model.parameters(), accumulated.parameters(), strict=True):
            if expected.grad is None:
                assert actual.grad is None
            else:
                torch.testing.assert_close(actual.grad, expected.grad, atol=2e-6, rtol=2e-4)
    finally:
        data.close()


def test_bf16_accumulation_keeps_fp32_gradients(tmp_path: Path) -> None:
    path = tmp_path / "teacher.bin"
    _write_dataset(path)
    data = TeacherDataset(path)
    try:
        sample = PolicyDataset(data)[0]
        batch = tuple(torch.stack([value] * 2) for value in sample)
        model = PolicyNetwork(
            8,
            1,
            architecture=GRID_TOWER_ATTENTION_ARCHITECTURE,
            attention_blocks=1,
            attention_heads=2,
        )
        args = argparse.Namespace(
            gradient_accumulation_steps=4, precision="bf16", auxiliary_loss_weight=1.0
        )
        result = _run_batch(model, batch, torch.device("cpu"), args, backward=True)
        assert torch.isfinite(result[0])
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients
        assert all(g.dtype == torch.float32 and torch.isfinite(g).all() for g in gradients)
    finally:
        data.close()


@pytest.mark.parametrize(
    "options", [["--gradient-accumulation-steps", "0"], ["--precision", "fp16"]]
)
def test_invalid_accumulation_precision(options) -> None:
    with pytest.raises(ValueError):
        parse_args(options)


def test_accumulated_training_counts_optimizer_updates(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "teacher.bin"
    _write_dataset(path, actions=(3,) * 5)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_supervised",
            "--dataset",
            str(path),
            "--artifact-dir",
            str(tmp_path / "runs"),
            "--epochs",
            "1",
            "--batch-size",
            "3",
            "--gradient-accumulation-steps",
            "4",
            "--model-channels",
            "8",
            "--model-blocks",
            "1",
            "--optimizer",
            "adamw",
            "--device",
            "cpu",
            "--no-eval-enabled",
            "--no-wandb",
        ],
    )
    supervised_main()
    checkpoint = next((tmp_path / "runs").glob("*/checkpoints/policy_best.pt"))
    saved = torch.load(checkpoint, weights_only=False)
    # Five training examples form effective batches of 3 and 2, not 5 updates.
    assert saved["optimizer_step"] == 2
    assert all(torch.isfinite(value).all() for value in saved["policy"].values())


@pytest.mark.parametrize(
    "architecture,config_label",
    [
        ("cell_stack_sequence_v7_suffix_dot", "suffix_dot"),
        ("cell_stack_sequence_v8_suffix_dot_local_fusion", "suffix_dot_local_fusion"),
        ("cell_stack_sequence_v9_suffix_goal_relative", "suffix_goal_relative"),
        ("cell_stack_sequence_v10_suffix_goal_bfs", "suffix_goal_bfs"),
        ("cell_stack_sequence_v11_candidate_motion", "candidate_motion"),
        ("cell_stack_sequence_v12_candidate_motion_nest", "candidate_motion_nest"),
        ("cell_stack_sequence_v13_candidate_motion_distance", "candidate_motion_distance"),
        (
            "cell_stack_sequence_v14_candidate_motion_distance_nest",
            "candidate_motion_distance_nest",
        ),
        (
            "cell_stack_sequence_v15_candidate_motion_distance_returns",
            "candidate_motion_distance_returns",
        ),
    ],
)
def test_suffix_bc_checkpoint_loads_into_ppo(
    tmp_path: Path, architecture: str, config_label: str
) -> None:
    from ahcrl.contests.ahc072.train_ppo import parse_args as ppo_args
    from ahcrl.contests.ahc072.train_supervised import save_policy_checkpoint

    args = parse_args(
        [
            "--config",
            f"contests/ahc-072/configs/supervised_bc_{config_label}_4096.toml",
            "--model-channels",
            "8",
            "--model-blocks",
            "1",
            "--model-attention-blocks",
            "1",
            "--model-attention-heads",
            "2",
        ]
    )
    ppo_config = ppo_args(
        [
            "--config",
            f"contests/ahc-072/configs/ppo_bc_{config_label}_4096.toml",
            "--init-checkpoint",
            str(tmp_path / "policy_best_score.pt"),
        ]
    )
    assert ppo_config.model_architecture == args.model_architecture == architecture
    model = PolicyNetwork(
        8,
        1,
        architecture=architecture,
        attention_blocks=1,
        attention_heads=2,
        history_length=8,
    )
    path = tmp_path / "policy_best_score.pt"
    save_policy_checkpoint(
        path,
        model,
        args,
        epoch=1,
        step=1,
        split_id="test",
        selection_metric="eval/score_mean",
        selection_value=1.0,
    )
    ppo = PPOModel(
        channels=8,
        blocks=1,
        architecture=architecture,
        attention_blocks=1,
        attention_heads=2,
        history_length=8,
    )
    load_policy_checkpoint(
        path,
        model=ppo,
        device=torch.device("cpu"),
        model_channels=8,
        model_blocks=1,
        model_architecture=architecture,
        model_attention_blocks=1,
        model_attention_heads=2,
        model_history_length=8,
    )
    for key, value in ppo.policy.state_dict().items():
        torch.testing.assert_close(value, model.policy.state_dict()[key])
    assert ppo.value.encoder.sequence_channels == 8
