"""Validate the active Modula trainer configurations."""

import importlib
from pathlib import Path

import pytest

from ahcrl.training.config import load_toml_config

TRAINERS = (
    "ahcrl.contests.ahc061.train_ppo",
    "ahcrl.contests.ahc063.train_ppo",
    "ahcrl.contests.ahc072.train_ppo",
    "ahcrl.contests.ahc072.train_supervised",
    "ahcrl.contests.c_league2026_2_open.train_ppo",
    "ahcrl.contests.c_league2026_2_open.train_supervised",
)


@pytest.mark.parametrize("trainer_name", TRAINERS)
def test_all_active_configs_load_and_default_to_zero_decay(trainer_name):
    trainer = importlib.import_module(trainer_name)
    assert trainer.DEFAULT_CONFIG["weight_decay"] == 0
    contest = trainer_name.split(".")[2].replace("ahc", "ahc-").replace("_", "-")
    kind = trainer_name.rsplit("_", 1)[1]
    for path in Path("contests", contest, "configs").glob(f"{kind}*.toml"):
        config = dict(trainer.DEFAULT_CONFIG)
        config.update(load_toml_config(path, defaults=trainer.DEFAULT_CONFIG))
        assert config["weight_decay"] == 0
