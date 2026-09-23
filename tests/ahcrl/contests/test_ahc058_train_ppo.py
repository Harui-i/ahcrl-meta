from pathlib import Path

import torch

from ahcrl.contests.ahc058.encoder import ACTION_COUNT, NUM_FEATURES
from ahcrl.contests.ahc058.model import PPOModel
from ahcrl.contests.ahc058.train_ppo import parse_args


def test_ppo_configs_and_cli_expose_modula_ewma_and_wandb() -> None:
    root = Path(__file__).resolve().parents[3]
    smoke = parse_args(["--config", str(root / "contests/ahc-058/configs/ppo_smoke.toml")])
    train = parse_args(["--config", str(root / "contests/ahc-058/configs/ppo_train.toml")])
    assert smoke.optimizer == "modula"
    assert smoke.proximal_ewma and smoke.proximal_ewma_com == 256.0
    assert smoke.wandb_enabled is False
    assert smoke.gamma == 1.0
    assert smoke.reward_scale is False
    assert train.optimizer == "modula"
    assert train.wandb_enabled is True
    assert train.gamma == 1.0
    assert train.reward_scale is False
    cli = parse_args(["--no-proximal-ewma", "--wandb", "--optimizer", "adamw"])
    assert cli.proximal_ewma is False
    assert cli.wandb_enabled is True
    assert cli.optimizer == "adamw"


def test_model_shapes_and_modula_graph() -> None:
    model = PPOModel(channels=8, blocks=1)
    logits, values = model(torch.zeros(3, NUM_FEATURES))
    assert logits.shape == (3, ACTION_COUNT)
    assert values.shape == (3,)
    assert model.modula_graph().kind == "parallel"
