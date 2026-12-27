import pytest
import torch

from ahcrl.contests.ahc061.encoder import (
    ACTION_FEATURE_DIM,
    BOARD_SIZE,
    CATEGORICAL_EXCLUDED_CHANNELS,
    CRITIC_FEATURE_SHAPE,
    NUM_PLANES,
    PLANE_ORACLE_PARAM_START,
    PLANE_PLAYER_SCORE_START,
    POSITION_PLANE_START,
)
from ahcrl.contests.ahc061.model import PPOModel
from ahcrl.contests.ahc061.token_model import RotaryAttention, TokenPolicy, TokenValue
from ahcrl.nn.modula import build_modula_parameter_specs
from ahcrl.nn.observation import RunningObservationNormalizer


def test_policy_value_output_shapes() -> None:
    model = PPOModel(channels=8, blocks=2, token_heads=2)
    x = torch.randn(3, NUM_PLANES, BOARD_SIZE, BOARD_SIZE)

    logits, value = model(x)

    assert logits.shape == (3, BOARD_SIZE * BOARD_SIZE)
    assert value.shape == (3,)
    assert isinstance(model.policy, TokenPolicy)
    assert isinstance(model.value, TokenValue)


def test_token_policy_and_value_are_individually_callable() -> None:
    policy = TokenPolicy(width=8, blocks=1, heads=2)
    value = TokenValue(width=8, blocks=1, heads=2)
    x = torch.randn(2, NUM_PLANES, BOARD_SIZE, BOARD_SIZE)
    critic_features = torch.randn(2, *CRITIC_FEATURE_SHAPE)

    assert policy(x).shape == (2, BOARD_SIZE * BOARD_SIZE)
    assert value(x, critic_features).shape == (2, 1)


def test_rotary_attention_validates_width_and_heads() -> None:
    with pytest.raises(ValueError, match="divisible by four times"):
        RotaryAttention(width=8, heads=0)
    with pytest.raises(ValueError, match="divisible by four times"):
        RotaryAttention(width=12, heads=2)


def test_actor_and_critic_have_independent_representations() -> None:
    model = PPOModel(channels=8, blocks=1, token_heads=2)

    assert model.policy.backbone.cell_encoder.weight is not model.value.backbone.cell_encoder.weight
    assert model.policy.backbone.player_ids is not model.value.backbone.player_ids

    x = torch.randn(2, NUM_PLANES, BOARD_SIZE, BOARD_SIZE)
    critic_features = torch.randn(2, *CRITIC_FEATURE_SHAPE)
    critic_loss = model.value_predictions(x, critic_features).square().mean()
    critic_loss.backward()

    actor_gradients = [
        parameter.grad
        for name, parameter in model.named_parameters()
        if not name.startswith("value.")
    ]
    critic_gradients = [
        parameter.grad for name, parameter in model.named_parameters() if name.startswith("value.")
    ]
    assert all(gradient is None for gradient in actor_gradients)
    assert all(gradient is not None for gradient in critic_gradients)


def test_actor_only_and_critic_only_apis_match_forward() -> None:
    model = PPOModel(channels=8, blocks=1, token_heads=2).eval()
    x = torch.randn(2, NUM_PLANES, BOARD_SIZE, BOARD_SIZE)
    critic_features = torch.randn(2, *CRITIC_FEATURE_SHAPE)
    af = torch.randn(2, ACTION_FEATURE_DIM, BOARD_SIZE, BOARD_SIZE)

    logits, values = model(x, critic_features, action_features=af)
    actor_logits = model.policy_logits(x, action_features=af)
    critic_values = model.value_predictions(x, critic_features)

    torch.testing.assert_close(actor_logits, logits)
    torch.testing.assert_close(critic_values, values)


def test_absent_player_tokens_are_masked_out() -> None:
    torch.manual_seed(0)
    model = PPOModel(channels=8, blocks=2, token_heads=2).eval()
    x = torch.zeros(2, NUM_PLANES, BOARD_SIZE, BOARD_SIZE)
    # Mark only players 0 and 1 as present.
    x[:, POSITION_PLANE_START + 0, 0, 0] = 1.0
    x[:, POSITION_PLANE_START + 1, 9, 9] = 1.0
    critic_features = torch.zeros(2, *CRITIC_FEATURE_SHAPE)

    perturbed = x.clone()
    perturbed[:, PLANE_PLAYER_SCORE_START + 5] = 42.0
    perturbed[:, PLANE_ORACLE_PARAM_START + 5 * 5 : PLANE_ORACLE_PARAM_START + 6 * 5] = 7.0
    perturbed_critic = critic_features.clone()
    perturbed_critic[:, 5, :] = 3.0

    with torch.no_grad():
        logits_a, value_a = model(x, critic_features)
        logits_b, value_b = model(perturbed, perturbed_critic)

    torch.testing.assert_close(logits_a, logits_b, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(value_a, value_b, atol=1e-6, rtol=1e-6)


def test_policy_value_model_runs_with_bfloat16_weights_and_inputs() -> None:
    model = PPOModel(channels=8, blocks=1, token_heads=2).to(dtype=torch.bfloat16).eval()
    x = torch.randn(1, NUM_PLANES, BOARD_SIZE, BOARD_SIZE, dtype=torch.bfloat16)
    af = torch.randn(1, ACTION_FEATURE_DIM, BOARD_SIZE, BOARD_SIZE, dtype=torch.bfloat16)

    logits, value = model(x, action_features=af)

    assert logits.dtype == torch.bfloat16
    assert value.dtype == torch.bfloat16
    assert torch.isfinite(logits).all()
    assert torch.isfinite(value).all()


def test_observation_normalizer_is_model_state_and_excludes_categorical_planes() -> None:
    model = PPOModel(channels=8, blocks=1, token_heads=2)
    normalizer = RunningObservationNormalizer(
        NUM_PLANES, epsilon=1e-8, excluded_channels=CATEGORICAL_EXCLUDED_CHANNELS
    )
    model.observation_normalizer = normalizer
    observations = torch.randn(4, NUM_PLANES, BOARD_SIZE, BOARD_SIZE)
    observations[:, 1:23] = (observations[:, 1:23] > 0).float()

    normalized = normalizer.update_and_normalize(observations)
    state = model.state_dict()

    assert "observation_normalizer.count" in state
    assert "observation_normalizer.mean" in state
    assert torch.equal(normalized[:, 1:23], observations[:, 1:23])
    assert torch.allclose(
        normalized[:, 23:].mean(dim=(0, 2, 3)),
        torch.zeros(NUM_PLANES - 23),
        atol=1e-5,
    )
    mean, invstd = normalizer.effective_affine()
    assert torch.equal(mean[:, 1:23], torch.zeros_like(mean[:, 1:23]))
    assert torch.equal(invstd[:, 1:23], torch.ones_like(invstd[:, 1:23]))


def test_critic_features_only_affect_value_head() -> None:
    model = PPOModel(channels=8, blocks=1, token_heads=2)
    x = torch.zeros(3, NUM_PLANES, BOARD_SIZE, BOARD_SIZE)
    x[:, POSITION_PLANE_START + 0, 0, 0] = 1.0
    x[:, POSITION_PLANE_START + 1, 1, 1] = 1.0
    zero_features = torch.zeros(3, *CRITIC_FEATURE_SHAPE)
    oracle_features = torch.rand(3, *CRITIC_FEATURE_SHAPE)

    zero_logits, zero_value = model(x, zero_features)
    oracle_logits, oracle_value = model(x, oracle_features)
    oracle_value.square().mean().backward()

    assert torch.equal(zero_logits, oracle_logits)
    assert zero_value.shape == oracle_value.shape == (3,)
    assert not torch.allclose(zero_value, oracle_value)
    assert model.value.backbone.critic_encoder is not None
    grad = model.value.backbone.critic_encoder.weight.grad
    assert grad is not None and grad.abs().sum().item() > 0.0


def test_query_policy_head_uses_action_features_and_supports_modula() -> None:
    model = PPOModel(channels=8, blocks=1, token_heads=2)
    specs = build_modula_parameter_specs(model)
    assert len(specs) == sum(1 for p in model.parameters() if p.requires_grad)

    x = torch.randn(2, NUM_PLANES, BOARD_SIZE, BOARD_SIZE)
    af = torch.zeros(2, ACTION_FEATURE_DIM, BOARD_SIZE, BOARD_SIZE)
    af[:, 4, 0, 0] = 1.0
    af[:, 5, 1, 1] = 1.0
    af[:, 0, 0, 0] = 0.5
    af[:, 0, 1, 1] = -0.2

    logits, value = model(x, action_features=af)
    actor_logits = model.policy_logits(x, action_features=af)
    assert logits.shape == (2, BOARD_SIZE * BOARD_SIZE)
    assert value.shape == (2,)
    torch.testing.assert_close(actor_logits, logits)

    logits_no_af = model.policy_logits(x)
    assert not torch.allclose(logits, logits_no_af)

    logits.square().mean().backward()
    for name, parameter in model.named_parameters():
        if name.startswith("policy.head."):
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
