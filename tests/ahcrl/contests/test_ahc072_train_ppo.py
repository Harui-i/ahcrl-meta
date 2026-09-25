from pathlib import Path

import torch

from ahcrl.contests.ahc072.encoder import ACTION_COUNT
from ahcrl.contests.ahc072.train_ppo import (
    DEFAULT_CONFIG,
    create_model,
    parse_args,
)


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
