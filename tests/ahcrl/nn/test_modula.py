import math

import pytest
import torch
from torch import nn

from ahcrl.contests.ahc061.model import PPOModel as AHC061PPOModel
from ahcrl.contests.ahc063.model import PPOModel as AHC063PPOModel
from ahcrl.nn.modula import (
    BoundedDiagonalGeometry,
    BoundedRMSVectorGeometry,
    ModularConv2d,
    ModularDepthwiseConv2d,
    ModularEmbedding,
    ModularLinear,
    build_modula_parameter_specs,
)


@pytest.mark.parametrize("shape", [(3, 5), (5, 3), (1, 9)])
def test_linear_projection_matches_scaled_polar_factor(shape: tuple[int, int]) -> None:
    layer = ModularLinear(shape[1], shape[0], bias=False)
    weight = torch.randn(shape)

    projected = layer.geometry.project(weight)

    expected = math.sqrt(shape[0] / shape[1])
    assert torch.linalg.svdvals(projected) == pytest.approx(
        torch.full((min(shape),), expected), rel=0.02, abs=0.02
    )


def test_embedding_geometry_leaves_zero_gradient_rows_untouched() -> None:
    embedding = ModularEmbedding(4, 3)
    gradient = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 1.0], [0.0, 0.0, 0.0]])

    update = embedding.geometry.dualize(gradient)

    assert update[[1, 3]].count_nonzero() == 0
    assert update[[0, 2]].norm(dim=1) == pytest.approx(torch.full((2,), math.sqrt(3)))


def test_linear_geometry_maps_zero_gradient_to_zero() -> None:
    layer = ModularLinear(3, 2, bias=False)

    update = layer.geometry.dualize(torch.zeros_like(layer.weight))

    assert update.count_nonzero() == 0


def test_linear_geometry_keeps_underflowing_finite_gradient_finite() -> None:
    layer = ModularLinear(64, 64, bias=False)
    gradient = torch.full_like(layer.weight, 1e-23)
    assert gradient.norm() == 0

    update = layer.geometry.dualize(gradient)

    assert torch.isfinite(update).all()
    assert update.norm() > 0


def test_bounded_rms_geometry_assigns_unit_natural_norm_and_projects() -> None:
    geometry = BoundedRMSVectorGeometry()
    direction = torch.tensor([1.0, -2.0, 3.0, -4.0])

    update = geometry.dualize(direction)

    assert update.square().mean().sqrt() == pytest.approx(torch.tensor(1.0))
    assert geometry.dualize(torch.zeros(3)).count_nonzero() == 0
    assert geometry.project(torch.tensor([3.0, 4.0])).square().mean().sqrt() == pytest.approx(
        torch.tensor(1.0)
    )


def test_bounded_diagonal_geometry_uses_linf_norm_and_projects() -> None:
    geometry = BoundedDiagonalGeometry()

    update = geometry.dualize(torch.tensor([-3.0, 0.0, 2.0]))
    projected = geometry.project(torch.tensor([-4.0, 0.5, 3.0]))

    assert update.abs().max() == pytest.approx(torch.tensor(1.0))
    assert geometry.dualize(torch.ones(3)).abs().max() == 1.0
    assert torch.equal(projected, torch.tensor([-1.0, 0.5, 1.0]))


def test_centered_bounded_diagonal_projects_around_identity() -> None:
    geometry = BoundedDiagonalGeometry(radius=2.0, center=1.0)

    projected = geometry.project(torch.tensor([-3.0, 1.0, 5.0]))

    assert torch.equal(projected, torch.tensor([-1.0, 1.0, 3.0]))
    assert geometry.boundary_saturation_fraction(projected) == pytest.approx(torch.tensor(2 / 3))


def test_one_hot_embedding_is_not_classified_as_linear() -> None:
    class SemanticModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = ModularEmbedding(5, 3)
            self.linear = ModularLinear(5, 3, bias=False)

    specs = build_modula_parameter_specs(SemanticModel())
    geometries = {spec.name: spec.geometry.name for spec in specs if spec.geometry is not None}

    assert geometries == {"embedding.weight": "embedding", "linear.weight": "linear"}


def test_grouped_and_depthwise_conv_projection_uses_separate_kernels() -> None:
    grouped = ModularConv2d(4, 6, kernel_size=3, groups=2, bias=False)
    depthwise = ModularDepthwiseConv2d(4, kernel_size=3, bias=False)

    grouped_projected = grouped.geometry.project(torch.randn_like(grouped.weight))
    depthwise_projected = depthwise.geometry.project(torch.randn_like(depthwise.weight))

    assert grouped_projected.shape == grouped.weight.shape
    assert depthwise_projected.shape == depthwise.weight.shape
    expected_depthwise_norm = math.sqrt(1 / 9)
    assert depthwise_projected.flatten(1).norm(dim=1) == pytest.approx(
        torch.full((4,), expected_depthwise_norm), rel=0.02, abs=0.02
    )


def test_unclassified_trainable_parameter_is_rejected() -> None:
    with pytest.raises(ValueError, match="unclassified trainable parameters"):
        build_modula_parameter_specs(nn.Linear(3, 2))


@pytest.mark.parametrize("container", [nn.ModuleDict, nn.ModuleList])
def test_containers_classify_without_connection_graph(container) -> None:
    children = [ModularLinear(3, 3), ModularLinear(3, 3)]
    module = (
        container(dict(zip(("first", "second"), children, strict=True)))
        if container is nn.ModuleDict
        else container(children)
    )
    assert len(build_modula_parameter_specs(module)) == 4


def test_custom_composite_classifies_without_graph():
    class Opaque(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = ModularLinear(3, 3)
            self.second = ModularLinear(3, 3)

    assert len(build_modula_parameter_specs(Opaque())) == 4


def test_standard_sequential_classifies_parameters():
    model = nn.Sequential(ModularLinear(3, 3), nn.ReLU(), ModularLinear(3, 2))
    assert {spec.name for spec in build_modula_parameter_specs(model)} == {
        name for name, _ in model.named_parameters()
    }


def test_sequential_subclass_classifies_without_graph():
    class OpaqueSequential(nn.Sequential):
        pass

    assert len(build_modula_parameter_specs(OpaqueSequential(ModularLinear(3, 3)))) == 2


@pytest.mark.parametrize("model_type", [AHC061PPOModel, AHC063PPOModel])
def test_contest_models_classify_every_trainable_parameter(
    model_type: type[nn.Module],
) -> None:
    model = model_type(channels=8, blocks=1)

    specs = build_modula_parameter_specs(model)

    assert {spec.name for spec in specs} == {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    assert {spec.role for spec in specs} == {"modular", "bounded"}
    assert all(spec.geometry is not None for spec in specs)
    for spec in specs:
        if spec.name.endswith("layer_scale") or spec.name.endswith("norm.weight"):
            assert spec.geometry is not None and spec.geometry.name == "bounded_diagonal"
        elif spec.name.endswith("bias"):
            assert spec.geometry is not None and spec.geometry.name == "bounded_rms_vector"


def test_modular_layers_keep_standard_state_dict_names() -> None:
    standard = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    modular = nn.Sequential(ModularLinear(3, 4), nn.ReLU(), ModularLinear(4, 2))

    modular.load_state_dict(standard.state_dict())

    x = torch.randn(5, 3)
    assert torch.equal(modular(x), standard(x))


@pytest.mark.parametrize("freeze_bias", [False, True])
def test_frozen_matrix_is_excluded_from_modula_specs(freeze_bias: bool) -> None:
    frozen = ModularLinear(4, 4)
    frozen.weight.requires_grad_(False)
    if freeze_bias:
        assert frozen.bias is not None
        frozen.bias.requires_grad_(False)
    model = nn.Sequential(frozen, ModularLinear(4, 2))
    specs = build_modula_parameter_specs(model)
    names = {spec.name for spec in specs}
    assert "0.weight" not in names
    assert ("0.bias" in names) == (not freeze_bias)
    assert names == {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }


def test_shared_parameter_is_registered_once() -> None:
    first = ModularLinear(3, 3, bias=False)
    second = ModularLinear(3, 3, bias=False)
    second.weight = first.weight
    model = nn.ModuleDict({"first": first, "second": second, "alias": first})
    specs = build_modula_parameter_specs(model)
    assert len(specs) == 1
    assert specs[0].name == "first.weight"
    assert specs[0].parameter is first.weight


def test_shared_parameter_with_conflicting_geometries_is_rejected() -> None:
    linear = ModularLinear(3, 3, bias=False)
    embedding = ModularEmbedding(3, 3)
    embedding.weight = linear.weight
    with pytest.raises(ValueError, match="conflicting Modula geometries"):
        build_modula_parameter_specs(nn.ModuleList([linear, embedding]))


def test_bounded_diagonal_unit_update_respects_small_radius() -> None:
    geometry = BoundedDiagonalGeometry(radius=0.125)
    assert torch.equal(
        geometry.dualize(torch.tensor([-2.0, 0.0, 3.0])), torch.tensor([-0.125, 0.0, 0.125])
    )


def test_rmsnorm_weight_is_classified_as_bounded_diagonal() -> None:
    norm = nn.RMSNorm(8)
    specs = build_modula_parameter_specs(norm)
    assert len(specs) == 1
    assert specs[0].name == "weight"
    assert specs[0].role == "bounded"
    assert specs[0].geometry == BoundedDiagonalGeometry(radius=1.0, center=1.0)
