import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ahcrl.contests.ahc072 import collect_policy_data
from ahcrl.contests.ahc072.collect_policy_data import _pick_actions, _read_checkpoint
from ahcrl.contests.ahc072.encoder import ACTION_COUNT
from ahcrl.contests.ahc072.model import GRID_TOWER_ATTENTION_ARCHITECTURE, PPOModel


def test_policy_data_collector_loads_and_uses_action_history(tmp_path) -> None:
    model = PPOModel(
        architecture=GRID_TOWER_ATTENTION_ARCHITECTURE,
        channels=8,
        spatial_blocks=1,
        attention_blocks=1,
        attention_heads=2,
        history_length=2,
    )
    checkpoint = tmp_path / "history.pt"
    torch.save(
        {
            "format_version": 1,
            "config": {
                "model_architecture": GRID_TOWER_ATTENTION_ARCHITECTURE,
                "model_channels": 8,
                "model_blocks": 1,
                "model_attention_blocks": 1,
                "model_attention_heads": 2,
                "model_history_length": 2,
            },
            "model": model.state_dict(),
            "progress": {"global_step": 10, "update": 1},
        },
        checkpoint,
    )

    loaded, _, _ = _read_checkpoint(checkpoint, torch.device("cpu"))
    assert loaded.history_length == 2
    floor = torch.zeros((1, 20, 20), dtype=torch.uint8)
    nests = torch.zeros_like(floor)
    stacks = torch.zeros((1, 8, 20, 20), dtype=torch.uint8)
    action_mask = torch.zeros((1, ACTION_COUNT), dtype=torch.bool)
    action_mask[0, 0] = True
    actions = _pick_actions(
        loaded,
        (floor, nests, stacks, action_mask),
        temperature=0.0,
        generator=torch.Generator().manual_seed(0),
        history=torch.full((1, 2), -1, dtype=torch.int32),
    )
    assert actions.tolist() == [0]


@pytest.mark.parametrize(
    ("checkpoint_config", "override", "expected"),
    [
        ({"max_operations": 512}, None, 512),
        ({"max_operations": 512}, 1024, 1024),
        ({}, None, 100_000),
    ],
)
def test_collection_operation_limit_reaches_env_and_metadata(
    tmp_path, monkeypatch, checkpoint_config, override, expected
) -> None:
    class FakeEnv:
        def __init__(self, command, num_envs, *, config, **kwargs):
            assert config["max_operations"] == expected
            self.obs = {
                "floor": np.ones((1, 20, 20), dtype=np.uint8),
                "nests": np.zeros((1, 20, 20), dtype=np.uint8),
                "stacks": np.zeros((1, 8, 20, 20), dtype=np.uint8),
                "action_mask": np.ones((1, ACTION_COUNT), dtype=np.uint8),
            }

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def visualizer_data(self):
            return [("20 4\n", "")]

        def step_mask(self, active, actions):
            return SimpleNamespace(obs=self.obs, done=np.array([False]))

    monkeypatch.setattr(collect_policy_data, "RustVecEnv", FakeEnv)
    monkeypatch.setattr(
        collect_policy_data,
        "_read_checkpoint",
        lambda *args: (None, checkpoint_config, {}),
    )
    monkeypatch.setattr(
        collect_policy_data,
        "_pick_actions",
        lambda *args, **kwargs: torch.zeros(1, dtype=torch.long),
    )
    output = tmp_path / "teacher.bin"
    options = [
        "--checkpoint",
        str(tmp_path / "checkpoint.pt"),
        "--output",
        str(output),
        "--steps",
        "1",
        "--num-envs",
        "1",
        "--device",
        "cpu",
    ]
    if override is not None:
        options += ["--max-operations", str(override)]
    metadata = collect_policy_data.run(collect_policy_data.parse_args(options))
    assert metadata["max_operations"] == expected
    assert json.loads(output.with_suffix(".bin.json").read_text())["max_operations"] == expected


@pytest.mark.parametrize("limit", [0, -1, 100_001])
def test_collection_rejects_invalid_operation_limit(limit) -> None:
    with pytest.raises(SystemExit):
        collect_policy_data.parse_args(
            [
                "--checkpoint",
                "checkpoint.pt",
                "--output",
                "teacher.bin",
                "--steps",
                "1",
                "--max-operations",
                str(limit),
            ]
        )
