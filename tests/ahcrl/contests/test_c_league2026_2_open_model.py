import pytest
import torch

from ahcrl.contests.c_league2026_2_open.encoder import ACTION_COUNT
from ahcrl.contests.c_league2026_2_open.model import BOARD_SIZE, PolicyNetwork, PPOModel
from ahcrl.nn.blocks import ConvNeXtBlock
from ahcrl.nn.modula import ModularEmbedding


@pytest.mark.parametrize("blocks", (1, 3))
def test_model_uses_configured_convnext_block_count_and_typed_embeddings(blocks: int) -> None:
    model = PPOModel(channels=12, blocks=blocks)

    for encoder in (model.policy.encoder, model.value.encoder):
        convnext_blocks = [module for module in encoder.trunk if isinstance(module, ConvNeXtBlock)]
        assert len(convnext_blocks) == blocks
        assert isinstance(encoder.target_embedding, ModularEmbedding)
        assert isinstance(encoder.occupied_embedding, ModularEmbedding)
        assert encoder.trunk[0].in_channels == 18
    assert isinstance(model.policy.line_position_embedding, ModularEmbedding)
    assert isinstance(model.policy.action_type_embedding, ModularEmbedding)
    assert model.policy.action_type_embedding.num_embeddings == 5


def test_model_accepts_binary_board_observations() -> None:
    model = PPOModel(channels=12, blocks=2)
    target = torch.randint(0, 2, (3, 30, 30))
    occupied = torch.randint(0, 2, (3, 30, 30))

    logits, values = model(target, occupied)

    assert logits.shape == (3, ACTION_COUNT)
    assert values.shape == (3,)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(values).all()


def test_action_lines_match_rust_direction_and_entrance_order() -> None:
    features = torch.arange(BOARD_SIZE * BOARD_SIZE).reshape(1, 1, BOARD_SIZE, BOARD_SIZE)

    lines = PolicyNetwork._extract_action_lines(features)

    assert lines.shape == (1, 4 * BOARD_SIZE, BOARD_SIZE, 1)
    for line in (0, 7, BOARD_SIZE - 1):
        assert torch.equal(lines[0, line, :, 0], features[0, 0, line, :])
        assert torch.equal(lines[0, BOARD_SIZE + line, :, 0], features[0, 0, line, :].flip(0))
        assert torch.equal(lines[0, 2 * BOARD_SIZE + line, :, 0], features[0, 0, :, line])
        assert torch.equal(lines[0, 3 * BOARD_SIZE + line, :, 0], features[0, 0, :, line].flip(0))


def test_model_rejects_non_positive_block_count() -> None:
    with pytest.raises(ValueError, match="model_blocks must be positive"):
        PPOModel(blocks=0)
