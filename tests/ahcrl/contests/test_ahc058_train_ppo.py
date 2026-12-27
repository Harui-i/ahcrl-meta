from pathlib import Path

import pytest
import torch

from ahcrl.contests.ahc058.encoder import (
    ACTION_COUNT,
    FEATURES_PER_MACHINE,
    LEVELS,
    MACHINES,
    NOOP_ACTION,
    NUM_FEATURES,
)
from ahcrl.contests.ahc058.model import PPOModel
from ahcrl.contests.ahc058.train_ppo import (
    DEFAULT_CONFIG,
    _compute_advantages,
    _entropy_coef,
    _learning_rate,
    _load_ewma_state,
    parse_args,
)
from ahcrl.nn.modula import build_modula_parameter_specs
from ahcrl.training import FP32MasterWeights, HybridModularOptimizer, PolicyEWMA, build_optimizer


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
    assert smoke.model_heads == 4
    assert train.optimizer == "modula"
    assert train.modula_project is False
    assert train.wandb_enabled is True
    assert train.gamma == 1.0
    assert train.reward_scale is False
    assert train.lr_warmup is True
    assert train.lr_warmup_fraction == 0.04
    assert train.lr_min_ratio == 0.04
    assert train.seed_group_size == 4
    assert train.grpo_weight == 0.35
    assert train.model_channels == 104
    assert train.model_blocks == 3
    assert train.model_heads == 4
    cli = parse_args(["--no-proximal-ewma", "--wandb", "--optimizer", "adamw"])
    assert cli.proximal_ewma is False
    assert cli.wandb_enabled is True
    assert cli.optimizer == "adamw"


def test_learning_rate_and_entropy_schedules() -> None:
    args = parse_args(
        [
            "--total-steps",
            "1000",
            "--lr",
            "0.2",
            "--lr-warmup-fraction",
            "0.1",
            "--lr-min-ratio",
            "0.1",
            "--entropy-coef",
            "0.003",
            "--entropy-coef-end",
            "0.001",
        ]
    )
    assert _learning_rate(args, 0) == 0.0
    assert _learning_rate(args, 50) == pytest.approx(0.1)
    assert _learning_rate(args, 100) == pytest.approx(0.2)
    assert _learning_rate(args, 550) == pytest.approx(0.11)
    assert _learning_rate(args, 1000) == pytest.approx(0.02)

    assert _entropy_coef(args, 0) == pytest.approx(0.003)
    assert _entropy_coef(args, 500) == pytest.approx(0.002)
    assert _entropy_coef(args, 1000) == pytest.approx(0.001)

    no_warmup = parse_args(["--no-lr-warmup", "--lr", "0.2", "--lr-min-ratio", "1.0"])
    assert _learning_rate(no_warmup, 0) == pytest.approx(0.2)
    assert _learning_rate(no_warmup, 500) == pytest.approx(0.2)

    with pytest.raises(ValueError, match="lr_warmup_fraction"):
        parse_args(["--lr-warmup-fraction", "0"])
    with pytest.raises(ValueError, match="seed_group_size"):
        parse_args(["--num-envs", "6", "--seed-group-size", "4"])
    with pytest.raises(ValueError, match="seed_stride"):
        parse_args(["--num-envs", "4", "--seed-group-size", "2", "--seed-stride", "2"])
    with pytest.raises(ValueError, match="seed_start"):
        parse_args(["--num-envs", "4", "--seed-group-size", "4", "--seed-start", "10001"])
    with pytest.raises(ValueError, match="rollout_steps"):
        parse_args(
            [
                "--num-envs",
                "4",
                "--seed-group-size",
                "2",
                "--seed-start",
                "0",
                "--grpo-weight",
                "0.5",
                "--rollout-steps",
                "128",
            ]
        )


def test_compute_advantages_blends_per_step_gae_and_grpo() -> None:
    args = parse_args(
        [
            "--num-envs",
            "4",
            "--seed-group-size",
            "2",
            "--seed-start",
            "0",
            "--rollout-steps",
            "500",
            "--grpo-weight",
            "0.5",
            "--adv-norm-floor",
            "0.02",
        ]
    )
    rollout = {
        "advantages": torch.tensor([[1.0, -1.0, 2.0, -2.0], [0.1, -0.1, 0.2, -0.2]]),
        "scores": torch.tensor([[0, 0, 0, 0], [5_600_000, 5_700_000, 5_500_000, 5_500_000]]),
        "dones": torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]),
    }
    adv = _compute_advantages(rollout, args, torch.device("cpu"))
    assert adv.shape == (8,)
    assert torch.isfinite(adv).all()
    # Second env in group 0 scored higher than first env, so GRPO boosts it.
    assert adv[1] > adv[0] or adv[5] > adv[4]

    incomplete = rollout | {"dones": torch.zeros(2, 4)}
    with pytest.raises(ValueError, match="final rollout step"):
        _compute_advantages(incomplete, args, torch.device("cpu"))


def test_model_shapes_and_modula_specs() -> None:
    model = PPOModel(channels=8, blocks=1, heads=4)
    logits, values = model(torch.zeros(3, NUM_FEATURES))
    assert logits.shape == (3, ACTION_COUNT)
    assert values.shape == (3,)
    assert build_modula_parameter_specs(model)


def test_model_machine_permutation_equivariance_and_invariance() -> None:
    torch.manual_seed(0)
    model = PPOModel(channels=16, blocks=2, heads=4)
    model.eval()

    batch = 4
    x = torch.randn(batch, NUM_FEATURES)
    perm = torch.tensor([7, 2, 9, 0, 5, 1, 8, 3, 6, 4])

    machine_dim = LEVELS * MACHINES * FEATURES_PER_MACHINE
    machines = x[:, :machine_dim].reshape(batch, LEVELS, MACHINES, FEATURES_PER_MACHINE)
    machines_perm = machines[:, :, perm, :].reshape(batch, machine_dim)
    x_perm = torch.cat((machines_perm, x[:, machine_dim:]), dim=-1)

    with torch.no_grad():
        logits, values = model(x)
        logits_perm, values_perm = model(x_perm)

    assert torch.allclose(values_perm, values, atol=1e-5, rtol=1e-5)
    assert torch.allclose(logits_perm[:, NOOP_ACTION], logits[:, NOOP_ACTION], atol=1e-5, rtol=1e-5)

    upgrade_logits = logits[:, : LEVELS * MACHINES].reshape(batch, LEVELS, MACHINES)
    upgrade_logits_perm = logits_perm[:, : LEVELS * MACHINES].reshape(batch, LEVELS, MACHINES)
    assert torch.allclose(upgrade_logits_perm, upgrade_logits[:, :, perm], atol=1e-5, rtol=1e-5)


def test_model_modula_optimizer_step() -> None:
    torch.manual_seed(0)
    model = PPOModel(channels=16, blocks=2, heads=4)
    master = FP32MasterWeights(model)
    optimizer = build_optimizer(model=model, master_weights=master, config=dict(DEFAULT_CONFIG))
    assert isinstance(optimizer, HybridModularOptimizer)
    optimizer.initialize_modular_parameters()
    master.copy_master_to_model()

    logits, values = model(torch.randn(4, NUM_FEATURES))
    loss = logits.square().mean() + values.square().mean()
    model.zero_grad(set_to_none=True)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    master.copy_gradients_from_model()
    grad_norm = optimizer.validate_gradients()
    assert grad_norm >= 0.0
    optimizer.step()
    master.copy_master_to_model()

    next_logits, next_values = model(torch.randn(4, NUM_FEATURES))
    assert torch.isfinite(next_logits).all()
    assert torch.isfinite(next_values).all()


def test_load_ewma_state_accepts_shared_and_legacy_checkpoint_formats() -> None:
    model = PPOModel(channels=8, blocks=1, heads=4)
    ewma = PolicyEWMA(model.policy, center_of_mass=8.0)
    with torch.no_grad():
        for p in model.policy.parameters():
            p.fill_(2.0)
    ewma.update(model.policy)

    # Current shared PolicyEWMA format
    restored_new = PolicyEWMA(model.policy, center_of_mass=8.0)
    _load_ewma_state(restored_new, ewma.state_dict())
    assert restored_new.weight == pytest.approx(ewma.weight)
    assert restored_new.age == pytest.approx(ewma.age)

    # Legacy ProximalPolicyEWMA format
    legacy_state = {
        "center_of_mass": ewma.center_of_mass,
        "total_weight": ewma.weight,
        "weighted_age": ewma.age,
        "master_parameters": [p.detach().cpu().clone() for p in ewma.parameters],
    }
    restored_legacy = PolicyEWMA(model.policy, center_of_mass=8.0)
    _load_ewma_state(restored_legacy, legacy_state)
    assert restored_legacy.weight == pytest.approx(ewma.weight)
    assert restored_legacy.age == pytest.approx(ewma.age)
    for expected, actual in zip(ewma.parameters, restored_legacy.parameters, strict=True):
        assert torch.equal(expected, actual)
