"""Check migrated settings against reference measurements from the removed allocator."""

import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from ahcrl.nn.modula import build_modula_parameter_specs
from ahcrl.training.config import load_toml_config

BASELINES = json.loads((Path(__file__).parent / "fixtures/modula_lr_migration.json").read_text())
TRAINERS = sorted({record["trainer"] for record in BASELINES})


def make_model(trainer: Any, config: dict[str, Any]) -> nn.Module:
    if trainer.__name__.endswith("train_ppo"):
        return trainer.create_model(argparse.Namespace(**config), torch.device("cpu"))
    if ".ahc072." in trainer.__name__:
        return trainer.PolicyNetwork(
            config["model_channels"],
            config["model_blocks"],
            architecture=config["model_architecture"],
            attention_blocks=config["model_attention_blocks"],
            attention_heads=config["model_attention_heads"],
            history_length=config["model_history_length"],
            auxiliary_tasks=tuple(config["auxiliary_tasks"]),
        )
    return trainer.PolicyNetwork(config["model_channels"], config["model_blocks"])


@pytest.fixture(scope="module", autouse=True)
def single_thread_reference():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("record", BASELINES, ids=lambda r: r["config"] or r["trainer"])
def test_lr_preserves_reference_update_rms_and_checkpoint_layout(record):
    trainer = importlib.import_module(record["trainer"])
    config = dict(trainer.DEFAULT_CONFIG)
    if record["config"] is not None:
        config.update(load_toml_config(Path(record["config"]), defaults=trainer.DEFAULT_CONFIG))
    assert config["lr"] == record["new_lr"]
    assert config["weight_decay"] == 0
    model = make_model(trainer, config)
    specs = build_modula_parameter_specs(model)
    assert sum(spec.parameter.numel() for spec in specs) == record["numel"]
    assert len(specs) == len({id(spec.parameter) for spec in specs})
    assert {spec.name for spec in specs} == {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    layout = {key: list(value.shape) for key, value in model.state_dict().items()}
    digest = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()
    assert digest == record["state_layout_sha256"]

    generator = torch.Generator().manual_seed(0)
    energy = 0.0
    for spec in specs:
        gradient = torch.randn(spec.parameter.shape, generator=generator)
        if spec.role == "bounded":
            gradient = gradient.sign()
        assert spec.geometry is not None
        direction = spec.geometry.dualize(gradient)
        energy += float(direction.double().square().sum())
    old_rms = record["old_lr"] * math.sqrt(record["old_direction_energy"] / record["numel"])
    new_rms = config["lr"] * math.sqrt(energy / record["numel"])
    assert new_rms == pytest.approx(old_rms, rel=0.01)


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
