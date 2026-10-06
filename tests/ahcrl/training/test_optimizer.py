from pathlib import Path

import pytest
import torch
from torch import nn

from ahcrl.nn.modula import (
    BoundedDiagonalGeometry,
    BoundedRMSVectorGeometry,
    ModularLinear,
    ModularSequential,
)
from ahcrl.training.checkpoint import (
    TrainingProgress,
    load_initial_model,
    load_training_checkpoint,
    save_training_checkpoint,
)
from ahcrl.training.optimizer import (
    FP32MasterWeights,
    HybridModularOptimizer,
    build_optimizer,
)


def _config(*, project: bool = False) -> dict[str, object]:
    return {
        "optimizer": "modula",
        "lr": 0.01,
        "weight_decay": 0.01,
        "modula_momentum": 0.95,
        "modula_nesterov": False,
        "modula_diagnostics_interval": 100,
        "modula_project": project,
        "max_grad_norm": 0.5,
    }


def _model() -> nn.Module:
    return ModularSequential(ModularLinear(3, 4), nn.LayerNorm(4), ModularLinear(4, 2))


def test_disabled_mass_allocation_uses_unit_geometry_updates() -> None:
    model = _model()
    master = FP32MasterWeights(model)
    config = _config() | {
        "modula_mass_allocation": False,
        "modula_momentum": 0.0,
        "weight_decay": 0.0,
    }
    optimizer = build_optimizer(model=model, master_weights=master, config=config)
    assert isinstance(optimizer, HybridModularOptimizer)
    assert all(spec.target_norm == 1.0 for spec in optimizer.specs)
    spec = next(spec for spec in optimizer.specs if spec.role == "modular")
    assert spec.geometry is not None
    parameter = dict(master.named_parameters())[spec.name]
    before = parameter.detach().clone()
    parameter.grad = torch.ones_like(parameter)
    expected_update = spec.geometry.dualize(parameter.grad, target_norm=1.0)
    optimizer.step()
    torch.testing.assert_close(parameter, before - optimizer.lr * expected_update)


def test_disabled_mass_allocation_preserves_zero_mass_freeze() -> None:
    model = ModularSequential(ModularLinear(3, 4, mass=0.0), ModularLinear(4, 2))
    master = FP32MasterWeights(model)
    optimizer = build_optimizer(
        model=model, master_weights=master, config=_config() | {"modula_mass_allocation": False}
    )
    assert isinstance(optimizer, HybridModularOptimizer)
    targets = {spec.name: spec.target_norm for spec in optimizer.specs}
    assert targets["0.weight"] == 0.0
    assert targets["1.weight"] == 1.0


def test_mass_allocation_flag_requires_boolean() -> None:
    model = _model()
    with pytest.raises(ValueError, match="modula_mass_allocation must be a boolean"):
        build_optimizer(
            model=model,
            master_weights=FP32MasterWeights(model),
            config=_config() | {"modula_mass_allocation": "false"},
        )


def test_disabled_mass_allocation_rejects_graph_overrides() -> None:
    model = _model()
    with pytest.raises(ValueError, match="overrides require enabled Modula mass allocation"):
        build_optimizer(
            model=model,
            master_weights=FP32MasterWeights(model),
            config=_config() | {"modula_mass_allocation": False},
            target_norm_overrides={"0.weight": 0.1},
        )


def _take_step(
    model: nn.Module, master: FP32MasterWeights, optimizer: HybridModularOptimizer
) -> None:
    model.zero_grad(set_to_none=True)
    optimizer.zero_grad(set_to_none=True)
    model(torch.ones(2, 3)).square().mean().backward()
    master.copy_gradients_from_model()
    optimizer.step()
    master.copy_master_to_model()


def test_master_weights_retain_fp32_updates_after_model_sync() -> None:
    model = _model().to(dtype=torch.bfloat16)
    master = FP32MasterWeights(model)
    before = master.parameters[0].detach().clone()
    update = torch.full_like(before, 1e-5)

    with torch.no_grad():
        master.parameters[0].add_(update)
    master.copy_master_to_model()

    assert torch.equal(master.parameters[0], before + update)
    model_weight = dict(model.named_parameters())["0.weight"]
    assert not torch.equal(master.parameters[0], model_weight.float())


def test_master_gradient_copy_reuses_storage() -> None:
    model = _model()
    master = FP32MasterWeights(model)
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)

    master.copy_gradients_from_model()
    gradient = master.parameters[0].grad
    assert gradient is not None

    for parameter in model.parameters():
        assert parameter.grad is not None
        parameter.grad.fill_(2.0)
    master.copy_gradients_from_model()

    assert master.parameters[0].grad is gradient
    assert torch.equal(gradient, torch.full_like(gradient, 2.0))


def test_hybrid_optimizer_updates_modular_and_bounded_parameters() -> None:
    model = _model()
    master = FP32MasterWeights(model)
    optimizer = build_optimizer(model=model, master_weights=master, config=_config())
    assert isinstance(optimizer, HybridModularOptimizer)
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}

    _take_step(model, master, optimizer)

    assert optimizer.momentum_buffers
    assert optimizer.bounded_first_moments
    assert optimizer.bounded_second_moments
    assert "optimizer/linear/update_spectral_norm" in optimizer.last_metrics
    assert "optimizer/bounded_rms_vector/update_natural_norm" in optimizer.last_metrics
    assert any(
        not torch.equal(before[name], parameter) for name, parameter in model.named_parameters()
    )


@pytest.mark.parametrize("nesterov", [False, True])
@pytest.mark.parametrize("project", [False, True])
def test_modular_update_matches_ema_reference(nesterov: bool, project: bool) -> None:
    model = ModularSequential(ModularLinear(3, 2, bias=False))
    master = FP32MasterWeights(model)
    config = _config(project=project)
    config["modula_nesterov"] = nesterov
    optimizer = build_optimizer(model=model, master_weights=master, config=config)
    assert isinstance(optimizer, HybridModularOptimizer)
    spec = optimizer.specs[0]
    assert spec.geometry is not None
    parameter = master.parameters[0]
    expected = parameter.detach().clone()
    momentum = torch.zeros_like(expected)
    gradients = [
        torch.tensor([[1.0, -2.0, 0.0], [0.5, 3.0, -1.0]]),
        torch.tensor([[-3.0, 0.5, 1.0], [2.0, -1.0, 0.5]]),
        torch.zeros_like(expected),
    ]
    for gradient in gradients:
        momentum = 0.95 * momentum + 0.05 * gradient
        direction = 0.05 * gradient + 0.95 * momentum if nesterov else momentum
        update = spec.geometry.dualize(direction, target_norm=spec.target_norm)
        expected = (1.0 - 0.01 * 0.01) * expected - 0.01 * update
        if project:
            expected = spec.geometry.project(expected)
        parameter.grad = gradient.clone()
        optimizer.step()
        torch.testing.assert_close(optimizer.momentum_buffers[spec.name], momentum)
        torch.testing.assert_close(parameter, expected)
        torch.testing.assert_close(parameter.grad, gradient)

    # A missing gradient skips decay and momentum as well as the update.
    parameter.grad = None
    optimizer.step()
    torch.testing.assert_close(parameter, expected)
    torch.testing.assert_close(optimizer.momentum_buffers[spec.name], momentum)


@pytest.mark.parametrize("project", [False, True])
def test_weight_projection_is_optional_after_zero_update(project: bool) -> None:
    model = ModularSequential(ModularLinear(2, 2, bias=False))
    master = FP32MasterWeights(model)
    config = _config(project=project)
    config["weight_decay"] = 0.0
    optimizer = build_optimizer(model=model, master_weights=master, config=config)
    assert isinstance(optimizer, HybridModularOptimizer)
    optimizer.initialize_modular_parameters()
    torch.testing.assert_close(
        torch.linalg.svdvals(master.parameters[0]), torch.ones(2), atol=0.02, rtol=0.02
    )
    with torch.no_grad():
        master.parameters[0].copy_(3.0 * torch.eye(2))
    master.parameters[0].grad = torch.zeros(2, 2)
    optimizer.step()
    if project:
        torch.testing.assert_close(
            torch.linalg.svdvals(master.parameters[0]), torch.ones(2), atol=0.02, rtol=0.02
        )
    else:
        assert torch.equal(master.parameters[0], 3.0 * torch.eye(2))
        assert optimizer.last_metrics["optimizer/linear/projection_displacement_rms"] == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("nesterov", [False, True])
@pytest.mark.parametrize("project", [False, True])
def test_cuda_graph_matches_eager_updates(nesterov: bool, project: bool) -> None:
    model = _model().cuda()
    eager_master = FP32MasterWeights(model)
    graph_master = FP32MasterWeights(model)
    config = _config(project=project)
    config["modula_nesterov"] = nesterov
    config["modula_diagnostics_interval"] = 3
    eager = build_optimizer(model=model, master_weights=eager_master, config=config)
    graph = build_optimizer(model=model, master_weights=graph_master, config=config)
    assert isinstance(eager, HybridModularOptimizer)
    assert isinstance(graph, HybridModularOptimizer)
    graph.enable_cuda_graph()
    for step in range(8):
        # Fresh storage exercises replay with replaced gradient tensors. Also
        # change the active set to require recapture after a missing gradient.
        for index, (eager_parameter, graph_parameter) in enumerate(
            zip(eager_master.parameters, graph_master.parameters, strict=True)
        ):
            gradient = torch.arange(
                eager_parameter.numel(), device="cuda", dtype=torch.float32
            ).reshape(eager_parameter.shape)
            gradient = (gradient + step).sin()
            missing = step == 4 and index == 0
            eager_parameter.grad = None if missing else gradient.clone()
            graph_parameter.grad = None if missing else gradient.clone()
        eager.step()
        graph.step()
        for expected, actual in zip(eager_master.parameters, graph_master.parameters, strict=True):
            torch.testing.assert_close(actual, expected)
        for name, buffer in eager.momentum_buffers.items():
            torch.testing.assert_close(graph.momentum_buffers[name], buffer)
        for name, moment in eager.bounded_first_moments.items():
            torch.testing.assert_close(graph.bounded_first_moments[name], moment)
            torch.testing.assert_close(
                graph.bounded_second_moments[name], eager.bounded_second_moments[name]
            )
        assert graph.bounded_steps == eager.bounded_steps
    assert graph._modular_cuda_graph is not None


def test_bounded_parameter_uses_global_lr_and_allocated_rms_budget() -> None:
    model = ModularSequential(ModularLinear(3, 2))
    master = FP32MasterWeights(model)
    config = _config()
    config["lr"] = 0.2
    config["weight_decay"] = 0.0
    optimizer = build_optimizer(model=model, master_weights=master, config=config)
    assert isinstance(optimizer, HybridModularOptimizer)
    bias_spec = next(spec for spec in optimizer.specs if spec.name == "0.bias")
    bias = dict(master.named_parameters())["0.bias"]
    before = bias.detach().clone()
    for parameter in master.parameters:
        parameter.grad = torch.ones_like(parameter)

    optimizer.step()

    update_rms = float((bias - before).square().mean().sqrt().item())
    assert update_rms == pytest.approx(0.2 * bias_spec.target_norm, rel=1e-5)


def test_bounded_parameters_remain_within_constraints_under_repeated_gradients() -> None:
    model = _model()
    master = FP32MasterWeights(model)
    config = _config()
    config["lr"] = 0.5
    optimizer = build_optimizer(model=model, master_weights=master, config=config)
    assert isinstance(optimizer, HybridModularOptimizer)
    specs = {spec.name: spec for spec in optimizer.specs}

    for _ in range(2000):
        for name, parameter in master.named_parameters():
            parameter.grad = torch.ones_like(parameter) if specs[name].role == "bounded" else None
        optimizer.step()

    parameters = dict(master.named_parameters())
    for name, parameter in parameters.items():
        geometry = specs[name].geometry
        assert geometry is not None
        if isinstance(geometry, BoundedRMSVectorGeometry):
            assert float(parameter.square().mean().sqrt().item()) <= geometry.radius + 1e-6
        elif isinstance(geometry, BoundedDiagonalGeometry):
            assert float(parameter.min().item()) >= geometry.center - geometry.radius
            assert float(parameter.max().item()) <= geometry.center + geometry.radius


@pytest.mark.parametrize("nesterov", [False, True])
@pytest.mark.parametrize("project", [False, True])
def test_modular_optimizer_checkpoint_resume_reproduces_next_step(
    tmp_path: Path, nesterov: bool, project: bool
) -> None:
    model = _model()
    master = FP32MasterWeights(model)
    config = _config(project=project)
    config["modula_nesterov"] = nesterov
    optimizer = build_optimizer(model=model, master_weights=master, config=config)
    assert isinstance(optimizer, HybridModularOptimizer)
    _take_step(model, master, optimizer)
    assert optimizer.state_dict()["format_version"] == 5
    path = save_training_checkpoint(
        tmp_path,
        model=model,
        optimizer=optimizer,
        config={"optimizer": "modula"},
        progress=TrainingProgress(global_step=1, update=1),
        extras={"master_weights": master.state_dict()},
    )

    resumed_model = _model()
    resumed_master = FP32MasterWeights(resumed_model)
    resumed_optimizer = build_optimizer(
        model=resumed_model, master_weights=resumed_master, config=config
    )
    assert isinstance(resumed_optimizer, HybridModularOptimizer)
    loaded = load_training_checkpoint(
        path,
        model=resumed_model,
        optimizer=resumed_optimizer,
        device=torch.device("cpu"),
    )
    resumed_master.load_state_dict(loaded.extras["master_weights"])
    resumed_master.copy_master_to_model()

    _take_step(model, master, optimizer)
    _take_step(resumed_model, resumed_master, resumed_optimizer)

    for expected, actual in zip(model.parameters(), resumed_model.parameters(), strict=True):
        assert torch.equal(expected, actual)


def test_checkpoint_rejects_optimizer_type_mismatch(tmp_path: Path) -> None:
    model = _model()
    adam = torch.optim.AdamW(model.parameters(), lr=0.01)
    path = save_training_checkpoint(
        tmp_path,
        model=model,
        optimizer=adam,
        config={"optimizer": "adamw"},
        progress=TrainingProgress(global_step=0, update=0),
        extras={},
    )
    resumed_model = _model()
    resumed_master = FP32MasterWeights(resumed_model)
    modula = build_optimizer(model=resumed_model, master_weights=resumed_master, config=_config())
    assert isinstance(modula, HybridModularOptimizer)

    try:
        load_training_checkpoint(
            path, model=resumed_model, optimizer=modula, device=torch.device("cpu")
        )
    except ValueError as error:
        assert "optimizer mismatch" in str(error)
    else:
        raise AssertionError("optimizer mismatch must be rejected")


@pytest.mark.parametrize("format_version", [3, 4])
def test_modular_optimizer_rejects_old_full_resume_but_allows_model_only(
    tmp_path: Path,
    format_version: int,
) -> None:
    model = _model()
    master = FP32MasterWeights(model)
    optimizer = build_optimizer(model=model, master_weights=master, config=_config())
    assert isinstance(optimizer, HybridModularOptimizer)
    path = save_training_checkpoint(
        tmp_path,
        model=model,
        optimizer=optimizer,
        config={"optimizer": "modula"},
        progress=TrainingProgress(global_step=0, update=0),
        extras={"master_weights": master.state_dict()},
    )
    payload = torch.load(path, weights_only=False)
    payload["optimizer"]["format_version"] = format_version
    torch.save(payload, path)

    initialized_model = _model()
    load_initial_model(path, model=initialized_model, device=torch.device("cpu"))
    for expected, actual in zip(model.parameters(), initialized_model.parameters(), strict=True):
        assert torch.equal(expected, actual)

    with pytest.raises(ValueError, match="unsupported Modula optimizer state format"):
        load_training_checkpoint(
            path,
            model=initialized_model,
            optimizer=optimizer,
            device=torch.device("cpu"),
        )


def test_modular_optimizer_rejects_nonfinite_gradient() -> None:
    model = _model()
    master = FP32MasterWeights(model)
    optimizer = build_optimizer(model=model, master_weights=master, config=_config())
    assert isinstance(optimizer, HybridModularOptimizer)
    master.parameters[0].grad = torch.full_like(master.parameters[0], float("inf"))

    with pytest.raises(FloatingPointError, match="non-finite gradient"):
        optimizer.validate_gradients()


def test_modular_optimizer_rejects_nonfinite_bounded_parameter() -> None:
    model = _model()
    master = FP32MasterWeights(model)
    optimizer = build_optimizer(model=model, master_weights=master, config=_config())
    assert isinstance(optimizer, HybridModularOptimizer)
    bounded_spec = next(spec for spec in optimizer.specs if spec.role == "bounded")
    parameter = dict(master.named_parameters())[bounded_spec.name]
    with torch.no_grad():
        parameter.fill_(float("inf"))
    for item in master.parameters:
        item.grad = torch.zeros_like(item)

    with pytest.raises(FloatingPointError, match="non-finite parameter after bounded update"):
        optimizer.step()
