from pathlib import Path

import torch
from torch import nn

from ahcrl.contests.ahc072.encoder import ACTION_COUNT, ACTIONS_PER_SOURCE, MAX_COLORS
from ahcrl.contests.ahc072.model import (
    GRID_TOWER_ATTENTION_ARCHITECTURE,
    TOWER_ATTENTION_ARCHITECTURE,
    PPOModel,
    _AttentionBoardEncoder,
)
from ahcrl.contests.ahc072.train_ppo import (
    DEFAULT_CONFIG,
    _model_policy_logits,
    _policy_distributions,
    _PPOInferenceMethods,
    create_model,
    parse_args,
    update_model,
)


def test_policy_logits_supports_actor_only_supervised_model() -> None:
    model = PPOModel(
        architecture=TOWER_ATTENTION_ARCHITECTURE,
        channels=8,
        spatial_blocks=1,
        attention_blocks=1,
        attention_heads=2,
    ).policy
    observations = (
        torch.zeros(1, 20, 20, dtype=torch.uint8),
        torch.zeros(1, 20, 20, dtype=torch.uint8),
        torch.zeros(1, 8, 20, 20, dtype=torch.uint8),
        torch.zeros(1, ACTION_COUNT, dtype=torch.uint8),
    )
    source_logits, conditional_logits = _model_policy_logits(
        model, observations, torch.zeros(1, dtype=torch.long)
    )
    assert source_logits.shape == (1, 400)
    assert conditional_logits.shape == (1, ACTION_COUNT // 400)


def test_defaults_use_modula_and_proximal_ewma() -> None:
    args = parse_args([])
    assert args.optimizer == "modula"
    assert args.proximal_ewma
    assert args.proximal_ewma_com == 256.0
    assert args.max_operations == 100_000
    assert DEFAULT_CONFIG["model_architecture"] == "cell_stack_sequence_v4_source_conditioned"


def test_cell_attention_ppo_config_keeps_compile_enabled() -> None:
    args = parse_args(
        [
            "--config",
            "contests/ahc-072/configs/ppo_modula_noewma_ezcur.toml",
            "--model-context",
            "attention",
            "--model-blocks",
            "2",
        ]
    )
    assert args.compile and args.total_steps == 20_000_000 and not args.proximal_ewma
    model = create_model(args, torch.device("cpu"))
    assert model.context == "attention"
    assert isinstance(model.policy.encoder, _AttentionBoardEncoder)
    assert isinstance(model.value.encoder, _AttentionBoardEncoder)
    assert len(model.policy.encoder.context.layers) == 2
    assert len(model.value.encoder.context.layers) == 2


def test_configured_operation_limit_and_generator_options_parse() -> None:
    args = parse_args(["--max-operations", "123", "--fixed-rho", "0.3", "--fixed-beta", "0.1"])
    assert args.max_operations == 123
    assert args.fixed_rho == 0.3
    assert args.fixed_beta == 0.1


def test_model_creation_from_smoke_config() -> None:
    args = parse_args(["--config", "contests/ahc-072/configs/ppo_smoke.toml"])
    model = create_model(args, torch.device("cpu"))
    assert model.architecture == "cell_stack_sequence_v4_source_conditioned"
    assert model.policy.encoder.board_size == 20
    assert model.value.encoder.board_size == 20
    source_logits, conditional_logits = model.policy_logits(
        torch.zeros(1, 20, 20, dtype=torch.uint8),
        torch.zeros(1, 20, 20, dtype=torch.uint8),
        torch.zeros(1, 8, 20, 20, dtype=torch.uint8),
        torch.zeros(1, ACTION_COUNT, dtype=torch.uint8),
        torch.zeros(1, dtype=torch.long),
    )
    assert source_logits.shape == (1, 400)
    assert conditional_logits.shape == (1, ACTION_COUNT // 400)


def test_model_creation_uses_maximum_board_size_when_training_on_fixed_board() -> None:
    args = parse_args(["--fixed-n", "12"])
    model = create_model(args, torch.device("cpu"))

    assert args.fixed_n == 12
    assert model.policy.encoder.board_size == 20
    assert model.value.encoder.board_size == 20


def test_fixed_board_crop_matches_full_padded_model_outputs_and_gradients() -> None:
    torch.manual_seed(1234)
    full = PPOModel(channels=8, spatial_blocks=1)
    cropped = PPOModel(channels=8, spatial_blocks=1, board_size=12)
    cropped.load_state_dict(full.state_dict())
    batch = 2
    board_size = 12
    floor = torch.zeros(batch, 20, 20, dtype=torch.uint8)
    floor[:, :board_size, :board_size] = 1
    nests = torch.zeros_like(floor)
    nests[:, :board_size, :board_size] = torch.randint(
        0, MAX_COLORS + 1, (batch, board_size, board_size), dtype=torch.uint8
    )
    stacks = torch.zeros(batch, 8, 20, 20, dtype=torch.uint8)
    for level in range(3):
        stacks[:, level, :board_size, :board_size] = torch.randint(
            1, MAX_COLORS + 1, (batch, board_size, board_size), dtype=torch.uint8
        )
    action_mask = torch.zeros(batch, ACTION_COUNT, dtype=torch.uint8)
    action_mask = action_mask.reshape(batch, 20, 20, ACTIONS_PER_SOURCE)
    action_mask[:, :board_size, :board_size, :40] = 1
    action_mask = action_mask.reshape(batch, ACTION_COUNT)
    observations = (floor, nests, stacks, action_mask)
    source_ids = torch.tensor([0, (board_size - 1) * 20 + board_size - 1])

    full_logits, full_value = full(*observations, source_ids)
    cropped_logits, cropped_value = cropped(*observations, source_ids)
    for actual, expected in zip(cropped_logits, full_logits, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(cropped_value, full_value, rtol=1e-5, atol=1e-6)

    cropped_distributions = _policy_distributions(cropped_logits, action_mask.bool(), source_ids)
    full_distributions = _policy_distributions(full_logits, action_mask.bool(), source_ids)
    cropped_loss = (
        sum(distribution.entropy().mean() for distribution in cropped_distributions)
        + cropped_value.square().mean()
    )
    full_loss = (
        sum(distribution.entropy().mean() for distribution in full_distributions)
        + full_value.square().mean()
    )
    cropped_loss.backward()
    full_loss.backward()
    parameters = zip(cropped.parameters(), full.parameters(), strict=True)
    for cropped_parameter, full_parameter in parameters:
        assert cropped_parameter.grad is not None
        assert full_parameter.grad is not None
        torch.testing.assert_close(
            cropped_parameter.grad, full_parameter.grad, rtol=1e-3, atol=1e-4
        )


def test_inference_method_wrappers_match_model_methods() -> None:
    model = PPOModel(channels=8, spatial_blocks=1)
    inference = _PPOInferenceMethods(model, compile_model=False)
    observations = (
        torch.ones(2, 20, 20, dtype=torch.uint8),
        torch.zeros(2, 20, 20, dtype=torch.uint8),
        torch.zeros(2, 8, 20, 20, dtype=torch.uint8),
        torch.zeros(2, ACTION_COUNT, dtype=torch.uint8),
    )
    sources = torch.tensor([0, 1])
    with torch.inference_mode():
        context = inference.actor_context(*observations)
        assert torch.equal(context[0], model.source_logits(*observations))
        wrapped_policy = inference.policy_logits_from_context(observations[0], sources, context)
        original_policy = model.policy_logits(*observations, sources)
        for wrapped, original in zip(wrapped_policy, original_policy, strict=True):
            assert torch.equal(wrapped, original)
        assert torch.equal(
            inference.value_predictions(*observations), model.value_predictions(*observations)
        )


def test_ppo_modula_config_enables_wandb_and_modula() -> None:
    args = parse_args(["--config", "contests/ahc-072/configs/ppo_modula.toml"])
    assert args.optimizer == "modula"
    assert args.wandb_enabled
    assert isinstance(args.artifact_dir, Path)


def test_tower_attention_ppo_config_requires_eager_mode() -> None:
    args = parse_args(["--config", "contests/ahc-072/configs/ppo_transformer.toml"])
    assert args.model_architecture == TOWER_ATTENTION_ARCHITECTURE
    assert args.optimizer == "modula"
    assert not args.compile
    model = create_model(args, torch.device("cpu"))
    assert model.architecture == TOWER_ATTENTION_ARCHITECTURE
    try:
        parse_args(["--model-architecture", TOWER_ATTENTION_ARCHITECTURE])
    except ValueError as error:
        assert "compile=false" in str(error)
    else:
        raise AssertionError("compiled tower attention was accepted")

    grid_args = parse_args(
        [
            "--model-architecture",
            GRID_TOWER_ATTENTION_ARCHITECTURE,
            "--model-channels",
            "8",
            "--model-attention-heads",
            "2",
        ]
    )
    assert grid_args.compile
    grid_model = create_model(grid_args, torch.device("cpu"))
    assert grid_model.architecture == GRID_TOWER_ATTENTION_ARCHITECTURE


def test_update_transfers_action_masks_by_minibatch(monkeypatch) -> None:
    class SmallModel(PPOModel):
        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.weight = nn.Parameter(torch.tensor(0.0))

        def forward(self, floor, nests, stacks, mask, source_ids):
            batch_size = floor.shape[0]
            assert batch_size <= 2
            return (
                torch.zeros(batch_size, 400) + self.weight,
                torch.zeros(batch_size, ACTION_COUNT // 400) + self.weight,
            ), self.weight.expand(batch_size)

    model = SmallModel()
    args = parse_args(["--config", "contests/ahc-072/configs/ppo_smoke.toml"])
    args.minibatch_size = 2
    masks = torch.zeros(1, 5, ACTION_COUNT, dtype=torch.bool)
    masks[..., 0] = True
    rollout = {
        "obs_floor": torch.zeros(1, 5, 20, 20, dtype=torch.uint8),
        "obs_nests": torch.zeros(1, 5, 20, 20, dtype=torch.uint8),
        "obs_stacks": torch.zeros(1, 5, 8, 20, 20, dtype=torch.uint8),
        "actions": torch.zeros(1, 5, dtype=torch.int64),
        "logprobs": torch.zeros(1, 5),
        "source_logprobs": torch.zeros(1, 5),
        "advantages": torch.arange(5, dtype=torch.float32).reshape(1, 5),
        "returns": torch.ones(1, 5),
        "masks": masks,
    }
    mask_transfer_sizes = []
    original_to = torch.Tensor.to

    def track_mask_transfers(tensor, *to_args, **to_kwargs):
        if tensor.dtype == torch.bool and tensor.ndim == 2 and tensor.shape[-1] == ACTION_COUNT:
            mask_transfer_sizes.append(tensor.shape[0])
        return original_to(tensor, *to_args, **to_kwargs)

    monkeypatch.setattr(torch.Tensor, "to", track_mask_transfers)
    stats = update_model(
        model,
        model,
        torch.optim.SGD(model.parameters(), lr=0.01),
        rollout,
        args,
        torch.device("cpu"),
    )

    assert stats["minibatch_count"] == 3
    assert sorted(mask_transfer_sizes) == [1, 1, 2, 2, 2, 2]
