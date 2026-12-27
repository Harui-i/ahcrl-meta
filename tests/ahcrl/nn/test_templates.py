"""Tests for Modula-compatible, TorchScript-traceable Actor-Critic templates."""

from __future__ import annotations

import pytest
import torch

from ahcrl.export import export_q4_torchscript
from ahcrl.nn import (
    GridActorCritic,
    MLPActorCritic,
    SetTransformerActorCritic,
    build_modula_parameter_specs,
    safe_amax,
)
from ahcrl.training import FP32MasterWeights, HybridModularOptimizer, build_optimizer


def _verify_modula_step(model: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
    specs = build_modula_parameter_specs(model)
    assert len(specs) > 0
    master = FP32MasterWeights(model)
    optimizer = build_optimizer(
        model=model,
        master_weights=master,
        config={
            "optimizer": "modula",
            "lr": 1e-3,
            "weight_decay": 0.0,
            "modula_momentum": 0.95,
            "modula_nesterov": False,
            "modula_project": False,
            "modula_diagnostics_interval": 1,
        },
    )
    assert isinstance(optimizer, HybridModularOptimizer)
    optimizer.initialize_modular_parameters()
    master.copy_master_to_model()
    logits, value = model(*inputs)
    loss = logits.square().mean() + value.square().mean()
    loss.backward()
    master.copy_gradients_from_model()
    grad_norm = optimizer.validate_gradients()
    assert grad_norm >= 0.0
    optimizer.step()
    master.copy_master_to_model()


@pytest.mark.parametrize("grid_attention", [False, True])
def test_grid_actor_critic_modula_and_q4_export(grid_attention: bool) -> None:
    model = GridActorCritic(
        board_channels=3,
        height=6,
        width=6,
        channels=16,
        blocks=2,
        per_cell_actions=2,
        global_actions=1,
        global_dim=4,
        global_context=True,
        grid_attention=grid_attention,
    )
    board = torch.randn(2, 3, 6, 6)
    global_feat = torch.randn(2, 4)
    logits, value = model(board, global_feat)
    assert logits.shape == (2, 2 * 6 * 6 + 1)
    assert value.shape == (2,)
    assert model.obs_keys == ("board", "global")
    _verify_modula_step(model, (board, global_feat))
    q4_bytes = export_q4_torchscript(model.policy, (board[:1], global_feat[:1]))
    assert len(q4_bytes) > 0


def test_set_transformer_actor_critic_modula_and_q4_export() -> None:
    model = SetTransformerActorCritic(
        token_dim=5,
        channels=16,
        blocks=2,
        num_heads=4,
        per_token_actions=2,
        global_actions=1,
        global_dim=3,
    )
    tokens = torch.randn(2, 10, 5)
    global_feat = torch.randn(2, 3)
    logits, value = model(tokens, global_feat)
    assert logits.shape == (2, 10 * 2 + 1)
    assert value.shape == (2,)
    assert model.obs_keys == ("tokens", "global")
    _verify_modula_step(model, (tokens, global_feat))
    q4_bytes = export_q4_torchscript(model.policy, (tokens[:1], global_feat[:1]))
    assert len(q4_bytes) > 0


def test_mlp_actor_critic_modula_and_q4_export() -> None:
    model = MLPActorCritic(obs_dim=12, action_dim=5, channels=32, blocks=2)
    obs = torch.randn(2, 12)
    logits, value = model(obs)
    assert logits.shape == (2, 5)
    assert value.shape == (2,)
    assert model.obs_keys == ("obs",)
    _verify_modula_step(model, (obs,))
    q4_bytes = export_q4_torchscript(model.policy, (obs[:1],))
    assert len(q4_bytes) > 0


def test_safe_amax_preserves_dtype_and_finite_bf16_gradients() -> None:
    x = torch.randn(2, 4, 8, dtype=torch.bfloat16, requires_grad=True)
    y = safe_amax(x, dim=-1)
    assert y.dtype == torch.bfloat16
    y.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
