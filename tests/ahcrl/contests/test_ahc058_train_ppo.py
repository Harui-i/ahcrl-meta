from pathlib import Path

import pytest
import torch

from ahcrl.contests.ahc058.encoder import ACTION_COUNT, NUM_FEATURES
from ahcrl.contests.ahc058.model import PPOModel
from ahcrl.contests.ahc058.train_ppo import _learning_rate, parse_args
from ahcrl.nn.modula import build_modula_parameter_specs


def test_ppo_configs_and_cli_expose_modula_ewma_and_wandb() -> None:
    root = Path(__file__).resolve().parents[3]
    smoke = parse_args(["--config", str(root / "contests/ahc-058/configs/ppo_smoke.toml")])
    train = parse_args(["--config", str(root / "contests/ahc-058/configs/ppo_train.toml")])
    assert smoke.optimizer == "modula"
    assert smoke.proximal_ewma and smoke.proximal_ewma_com == 256.0
    assert smoke.wandb_enabled is False
    assert smoke.gamma == 1.0
    assert smoke.reward_scale is False
    assert smoke.lr_warmup is True
    assert smoke.lr_warmup_fraction == 0.1
    assert train.optimizer == "modula"
    assert train.wandb_enabled is True
    assert train.gamma == 1.0
    assert train.reward_scale is False
    assert train.lr_warmup is True
    assert train.lr_warmup_fraction == 0.1
    cli = parse_args(["--no-proximal-ewma", "--wandb", "--optimizer", "adamw"])
    assert cli.proximal_ewma is False
    assert cli.wandb_enabled is True
    assert cli.optimizer == "adamw"


def test_learning_rate_warmup_is_linear_and_configurable() -> None:
    args = parse_args(["--total-steps", "1000", "--lr", "0.2", "--lr-warmup-fraction", "0.1"])
    assert _learning_rate(args, 0) == 0.0
    assert _learning_rate(args, 50) == pytest.approx(0.1)
    assert _learning_rate(args, 100) == pytest.approx(0.2)
    assert _learning_rate(args, 500) == pytest.approx(0.2)

    no_warmup = parse_args(["--no-lr-warmup", "--lr", "0.2"])
    assert _learning_rate(no_warmup, 0) == pytest.approx(0.2)

    with pytest.raises(ValueError, match="lr_warmup_fraction"):
        parse_args(["--lr-warmup-fraction", "0"])


def test_model_shapes_and_modula_specs() -> None:
    model = PPOModel(channels=8, blocks=1)
    logits, values = model(torch.zeros(3, NUM_FEATURES))
    assert logits.shape == (3, ACTION_COUNT)
    assert values.shape == (3,)
    assert build_modula_parameter_specs(model)
