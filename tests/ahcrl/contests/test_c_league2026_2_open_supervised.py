import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from ahcrl.contests.c_league2026_2_open.encoder import ACTION_COUNT, BOARD_SIZE
from ahcrl.contests.c_league2026_2_open.model import PPOModel
from ahcrl.contests.c_league2026_2_open.train_ppo import parse_args as parse_ppo_args
from ahcrl.contests.c_league2026_2_open.train_supervised import (
    MAGIC,
    TeacherDataset,
    TeacherDatasetView,
    _action_mask,
    load_policy_checkpoint,
    parse_args,
)
from ahcrl.contests.c_league2026_2_open.train_supervised import (
    main as supervised_main,
)


def _pack_board(board: np.ndarray) -> bytes:
    return np.packbits(board.astype(np.uint8).ravel(), bitorder="little").tobytes()


def _write_dataset(path: Path, episode_count: int = 2) -> tuple[np.ndarray, np.ndarray]:
    target = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
    target[0, 0] = 1
    occupied = np.zeros_like(target)
    occupied[0, 0] = 1
    with path.open("wb") as file:
        file.write(MAGIC)
        file.write(struct.pack("<Q", episode_count))
        for index in range(episode_count):
            seed, action = 10 + index, 30 + index
            file.write(struct.pack("<Q", seed))
            file.write(_pack_board(target))
            file.write(struct.pack("<H", 1))
            file.write(_pack_board(occupied))
            file.write(bytes((action,)))
    return target, occupied


def test_teacher_dataset_decodes_packed_episode_snapshots(tmp_path: Path) -> None:
    path = tmp_path / "teacher.bin"
    target, occupied = _write_dataset(path)
    dataset = TeacherDataset(path)
    try:
        assert len(dataset) == 2
        item_target, item_occupied, action = dataset[1]
        assert np.array_equal(item_target.numpy(), target)
        assert np.array_equal(item_occupied.numpy(), occupied)
        assert action.item() == 31
        view = TeacherDatasetView(dataset, [1])
        assert view[0][2].item() == 31
    finally:
        dataset.close()


def test_action_mask_matches_four_entrance_directions() -> None:
    occupied = torch.zeros((1, BOARD_SIZE, BOARD_SIZE), dtype=torch.bool)
    occupied[0, 3, 0] = True
    occupied[0, 5, BOARD_SIZE - 1] = True
    occupied[0, 0, 7] = True
    occupied[0, BOARD_SIZE - 1, 9] = True

    mask = _action_mask(occupied)

    assert mask.shape == (1, ACTION_COUNT)
    assert not mask[0, 3]
    assert not mask[0, BOARD_SIZE + 5]
    assert not mask[0, 2 * BOARD_SIZE + 7]
    assert not mask[0, 3 * BOARD_SIZE + 9]
    assert mask[0, ACTION_COUNT - 1]


def test_supervised_config_reads_toml_and_cli_overrides(tmp_path: Path) -> None:
    config_path = tmp_path / "supervised.toml"
    config_path.write_text(
        "[training]\nepochs = 3\nbatch_size = 16\n"
        "[model]\nchannels = 8\nblocks = 1\n"
        '[wandb]\nenabled = false\ntags = ["test"]\n'
    )

    args = parse_args(["--config", str(config_path), "--epochs", "5"])

    assert args.epochs == 5
    assert args.batch_size == 16
    assert args.model_channels == 8
    assert args.model_blocks == 1
    assert args.wandb_enabled is False
    assert args.wandb_tags == ["test"]

    defaults = parse_args([])
    adamw = parse_args(["--optimizer", "adamw", "--lr", "0.001"])
    assert defaults.optimizer == "modula"
    assert defaults.lr == 0.0017157516
    assert adamw.optimizer == "adamw"
    assert adamw.lr == 0.001
    assert defaults.log_interval_steps == 100
    assert defaults.validation_interval_steps == 1_000


def test_supervised_config_rejects_unknown_keys(tmp_path: Path) -> None:
    config_path = tmp_path / "invalid.toml"
    config_path.write_text("[training]\nnot_a_setting = 1\n")

    with pytest.raises(ValueError, match="unknown config keys"):
        parse_args(["--config", str(config_path)])


def test_supervised_policy_checkpoint_initializes_only_ppo_policy(tmp_path: Path) -> None:
    source = PPOModel(channels=8, blocks=1)
    destination = PPOModel(channels=8, blocks=1)
    value_before = {key: tensor.clone() for key, tensor in destination.value.state_dict().items()}
    path = tmp_path / "policy.pt"
    torch.save(
        {
            "format": "c_league2026_2_supervised_policy_v1",
            "model_channels": 8,
            "model_blocks": 1,
            "policy": source.policy.state_dict(),
        },
        path,
    )

    load_policy_checkpoint(
        path,
        policy=destination.policy,
        device=torch.device("cpu"),
        model_channels=8,
        model_blocks=1,
    )

    for key, tensor in source.policy.state_dict().items():
        assert torch.equal(destination.policy.state_dict()[key], tensor)
    for key, tensor in value_before.items():
        assert torch.equal(destination.value.state_dict()[key], tensor)


def test_ppo_initial_checkpoint_is_incompatible_with_resume(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        parse_ppo_args(["--resume-dir", str(tmp_path), "--init-checkpoint", str(tmp_path / "p.pt")])


def test_supervised_training_logs_to_wandb_and_saves_best_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_path = tmp_path / "teacher.bin"
    _write_dataset(dataset_path, episode_count=6)
    run_root = tmp_path / "runs"
    config_path = tmp_path / "supervised.toml"
    config_path.write_text(
        f'[training]\ndataset = "{dataset_path}"\nartifact_dir = "{run_root}"\n'
        "epochs = 1\nbatch_size = 1\nlog_interval_steps = 2\n"
        'validation_interval_steps = 3\nlr = 0.001\nweight_decay = 0.0\noptimizer = "adamw"\n'
        'validation_fraction = 0.34\nseed = 7\ndevice = "cpu"\nnum_workers = 0\n'
        "[model]\nchannels = 4\nblocks = 1\n"
        '[wandb]\nenabled = true\nmode = "offline"\nproject = "test-project"\n'
    )
    logged: list[tuple[dict[str, Any], int]] = []
    settings_seen: list[Any] = []

    class FakeRun:
        def log(self, metrics: dict[str, Any], *, step: int) -> None:
            logged.append((metrics, step))

    def fake_init(
        settings: Any, *, resolved_config: dict[str, Any], run_id: str | None, step_metric: str = ""
    ) -> FakeRun:
        settings_seen.append((settings, resolved_config, run_id, step_metric))
        return FakeRun()

    monkeypatch.setattr("ahcrl.contests.c_league2026_2_open.train_supervised.init_wandb", fake_init)
    monkeypatch.setattr(
        "ahcrl.contests.c_league2026_2_open.train_supervised.finish_wandb", lambda run: None
    )
    monkeypatch.setattr(sys, "argv", ["train_supervised", "--config", str(config_path)])

    supervised_main()

    assert len(settings_seen) == 1
    settings, resolved_config, run_id, step_metric = settings_seen[0]
    assert settings.enabled is True
    assert resolved_config["model_channels"] == 4
    assert run_id is None
    assert step_metric == "optimizer_step"
    assert [step for _, step in logged] == [2, 3, 4]
    assert "train/loss" in logged[0][0]
    assert "validation/accuracy" in logged[1][0]
    assert "epoch/train_loss" in logged[2][0]
    run_dir = next(run_root.iterdir())
    assert (run_dir / "config.json").is_file()
    assert (run_dir / "checkpoints" / "policy_best.pt").is_file()
