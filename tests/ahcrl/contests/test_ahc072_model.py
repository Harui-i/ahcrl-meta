import torch

from ahcrl.contests.ahc072.encoder import (
    ACTION_COUNT,
    ACTIONS_PER_SOURCE,
    MAX_BOARD_SIZE,
    MAX_STACK_HEIGHT,
)
from ahcrl.contests.ahc072.model import PPOModel
from ahcrl.contests.ahc072.train_ppo import (
    _action_logprob,
    _policy_distributions,
    _policy_entropy,
)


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

    (source_logits, conditional_logits), values = model(floor, nests, stacks, action_mask)

    assert source_logits.shape == (1, MAX_BOARD_SIZE * MAX_BOARD_SIZE)
    assert conditional_logits.shape == (1, MAX_BOARD_SIZE * MAX_BOARD_SIZE, ACTIONS_PER_SOURCE)
    assert values.shape == (1,)
    assert torch.isfinite(source_logits).all()
    assert torch.isfinite(conditional_logits).all()
    assert torch.isfinite(values).all()


def test_autoregressive_policy_respects_source_and_conditional_masks() -> None:
    source_logits = torch.tensor([[0.0, 2.0] + [0.0] * 398])
    conditional_logits = torch.zeros(1, 400, ACTIONS_PER_SOURCE)
    conditional_logits[0, 1, 1] = 3.0
    mask = torch.zeros(1, ACTION_COUNT, dtype=torch.bool)
    mask[0, 0] = True
    mask[0, ACTIONS_PER_SOURCE + 1] = True
    distributions = _policy_distributions((source_logits, conditional_logits), mask)

    assert distributions[0].probs[0, 2:].sum() == 0
    assert distributions[1].probs[0, 1, 1] == 1
    actions = torch.tensor([ACTIONS_PER_SOURCE + 1])
    expected = distributions[0].log_prob(torch.tensor([1]))
    torch.testing.assert_close(_action_logprob(distributions, actions), expected)
    torch.testing.assert_close(_policy_entropy(distributions), distributions[0].entropy())
