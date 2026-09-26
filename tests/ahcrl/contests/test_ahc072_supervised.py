import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ahcrl.contests.ahc072.encoder import ACTION_COUNT, ACTIONS_PER_SOURCE
from ahcrl.contests.ahc072.model import TOWER_ATTENTION_ARCHITECTURE, PPOModel
from ahcrl.contests.ahc072.train_supervised import (
    MAGIC,
    PolicyNetwork,
    TeacherDataset,
    _action_mask,
    _loss_and_accuracy,
    _split_episodes,
    load_policy_checkpoint,
    parse_args,
)
from ahcrl.contests.ahc072.train_supervised import main as supervised_main


def _write_dataset(path: Path) -> None:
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
        file.write(MAGIC + struct.pack("<Q", 2))
        for seed in (11, 12):
            file.write(struct.pack("<QBB", seed, 12, 4))
            file.write(floor.tobytes() + nests.tobytes())
            file.write(struct.pack("<I", 1))
            file.write(stacks.tobytes())
            file.write(struct.pack("<I", 3))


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


def test_loss_and_checkpoint_load(tmp_path: Path) -> None:
    path = tmp_path / "teacher.bin"
    _write_dataset(path)
    dataset = TeacherDataset(path)
    try:
        model = PolicyNetwork(8, 1)
        batch = tuple(value[None] for value in dataset[0])
        loss, source_accuracy, action_accuracy, joint_accuracy = _loss_and_accuracy(
            model, batch, torch.device("cpu")
        )
        assert torch.isfinite(loss)
        assert 0 <= source_accuracy <= 1
        assert 0 <= action_accuracy <= 1
        assert 0 <= joint_accuracy <= 1
        loss.backward()
        checkpoint = tmp_path / "policy_best.pt"
        torch.save(
            {
                "format": "ahc072_supervised_policy_v1",
                "model_channels": 8,
                "model_blocks": 1,
                "policy": model.policy.state_dict(),
            },
            checkpoint,
        )
        ppo = PPOModel(channels=8, spatial_blocks=1)
        load_policy_checkpoint(
            checkpoint, model=ppo, device=torch.device("cpu"), model_channels=8, model_blocks=1
        )
        for name, value in model.policy.state_dict().items():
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
            "format": "ahc072_supervised_policy_v2",
            "model_architecture": TOWER_ATTENTION_ARCHITECTURE,
            "model_channels": 8,
            "model_blocks": 1,
            "model_attention_blocks": 1,
            "model_attention_heads": 2,
            "policy": model.policy.state_dict(),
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
        "[wandb]\nenabled = false\n"
    )
    monkeypatch.setattr(sys, "argv", ["train_supervised", "--config", str(config_path)])
    supervised_main()
    assert len(list((tmp_path / "runs").glob("*/checkpoints/policy_best.pt"))) == 1
