import pytest
import torch

from ahcrl.contests.c_league2026_2_open.encoder import ACTION_COUNT
from ahcrl.contests.c_league2026_2_open.model import PPOModel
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
    assert isinstance(model.policy.direction_embedding, ModularEmbedding)
    assert isinstance(model.policy.terminate_embedding, ModularEmbedding)


def test_model_accepts_binary_board_observations() -> None:
    model = PPOModel(channels=12, blocks=2)
    target = torch.randint(0, 2, (3, 30, 30))
    occupied = torch.randint(0, 2, (3, 30, 30))

    logits, values = model(target, occupied)

    assert logits.shape == (3, ACTION_COUNT)
    assert values.shape == (3,)


def test_model_rejects_non_positive_block_count() -> None:
    with pytest.raises(ValueError, match="model_blocks must be positive"):
        PPOModel(blocks=0)
