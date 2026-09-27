from pathlib import Path

import torch
from torch import nn

from ahcrl.contests.ahc072.encoder import ACTION_COUNT
from ahcrl.contests.ahc072.model import TOWER_ATTENTION_ARCHITECTURE, PPOModel
from ahcrl.contests.ahc072.train_ppo import (
    DEFAULT_CONFIG,
    _model_policy_logits,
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


def test_configured_operation_limit_and_generator_options_parse() -> None:
    args = parse_args(["--max-operations", "123", "--fixed-rho", "0.3", "--fixed-beta", "0.1"])
    assert args.max_operations == 123
    assert args.fixed_rho == 0.3
    assert args.fixed_beta == 0.1


def test_model_creation_from_smoke_config() -> None:
    args = parse_args(["--config", "contests/ahc-072/configs/ppo_smoke.toml"])
    model = create_model(args, torch.device("cpu"))
    assert model.architecture == "cell_stack_sequence_v4_source_conditioned"
    source_logits, conditional_logits = model.policy_logits(
        torch.zeros(1, 20, 20, dtype=torch.uint8),
        torch.zeros(1, 20, 20, dtype=torch.uint8),
        torch.zeros(1, 8, 20, 20, dtype=torch.uint8),
        torch.zeros(1, ACTION_COUNT, dtype=torch.uint8),
        torch.zeros(1, dtype=torch.long),
    )
    assert source_logits.shape == (1, 400)
    assert conditional_logits.shape == (1, ACTION_COUNT // 400)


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
