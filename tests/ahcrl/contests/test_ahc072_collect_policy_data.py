import torch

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
