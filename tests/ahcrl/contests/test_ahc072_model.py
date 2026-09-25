import torch

from ahcrl.contests.ahc072.encoder import (
    ACTION_COUNT,
    ACTIONS_PER_SOURCE,
    MAX_BOARD_SIZE,
    MAX_STACK_HEIGHT,
)
from ahcrl.contests.ahc072.model import PPOModel


def test_ahc072_model_outputs_policy_and_value() -> None:
    model = PPOModel(channels=8, spatial_blocks=1)
    floor = torch.zeros(1, MAX_BOARD_SIZE, MAX_BOARD_SIZE, dtype=torch.uint8)
    floor[:, :12, :12] = 1
    nests = torch.zeros_like(floor)
    stacks = torch.zeros(1, MAX_STACK_HEIGHT, MAX_BOARD_SIZE, MAX_BOARD_SIZE, dtype=torch.uint8)
    stacks[0, 0, 5, 5] = 1  # color 0 is encoded as one; zero denotes an empty slot.
    action_mask = torch.zeros(1, ACTION_COUNT, dtype=torch.uint8)
    source = 5 * MAX_BOARD_SIZE + 5
    action_mask[0, source * ACTIONS_PER_SOURCE : source * ACTIONS_PER_SOURCE + 4] = 1

    logits, values = model(floor, nests, stacks, action_mask)

    assert logits.shape == (1, ACTION_COUNT)
    assert values.shape == (1,)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(values).all()
