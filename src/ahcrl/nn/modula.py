"""Architecture-aware optimization geometry for PyTorch modules.

Convolutional geometries use a kernel-matrix approximation; they are not exact
operator norms of the spatial convolution.  This module intentionally requires
trainable parameters to be classified by semantic module type instead of shape.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, cast, runtime_checkable

import torch
import torch.nn.functional as F
from torch import nn

__all__ = [
    "BoundedDiagonalGeometry",
    "BoundedRMSVectorGeometry",
    "ModularReadoutConv2d",
    "ModularReadoutLinear",
    "DEFAULT_LAYER_SCALE_RADIUS",
    "ModulaParameterSpec",
    "ModularConv2d",
    "ModularDepthwiseConv2d",
    "ModularEmbedding",
    "ModularLinear",
    "ModularResidual",
    "build_modula_parameter_specs",
    "mark_bounded_diagonal_parameter",
    "mark_bounded_rms_parameter",
]

DEFAULT_BOUND_RADIUS = 1.0
DEFAULT_VECTOR_RADIUS = 8.0
DEFAULT_NORM_GAIN_RADIUS = 1.0
DEFAULT_LAYER_SCALE_RADIUS = 1.0
DEFAULT_READOUT_GAIN_MIN = 0.125
DEFAULT_READOUT_GAIN_MAX = 8.0


def _validate_positive_finite(value: float, *, name: str) -> float:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value}")
    return value


def _polar_newton_schulz(matrix: torch.Tensor) -> torch.Tensor:
    """Approximate the polar factor with Jiacheng's fixed six-step iteration."""
    if matrix.ndim < 2:
        raise ValueError(f"polar input must contain matrices, got shape={tuple(matrix.shape)}")
    transpose = matrix.shape[-2] > matrix.shape[-1]
    x = matrix.mT if transpose else matrix
    # Computing the Frobenius norm squares the entries, so a finite, tiny
    # direction can underflow to a zero norm.  Clamping by ``tiny`` would then
    # amplify that direction enough for the Newton--Schulz polynomial to
    # overflow.  sqrt(tiny) is the smallest safe norm floor for this reduction
    # and lets numerically insignificant directions decay toward a zero update.
    norm_floor = math.sqrt(torch.finfo(x.dtype).tiny)
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp_min(norm_floor)
    coefficients = (
        (3955 / 1024, -8306 / 1024, 5008 / 1024),
        (3735 / 1024, -6681 / 1024, 3463 / 1024),
        (3799 / 1024, -6499 / 1024, 3211 / 1024),
        (4019 / 1024, -6385 / 1024, 2906 / 1024),
        (2677 / 1024, -3029 / 1024, 1162 / 1024),
        (2172 / 1024, -1833 / 1024, 682 / 1024),
    )
    for a, b, c in coefficients:
        gram = x @ x.mT
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.mT if transpose else x


def _row_normalize(matrix: torch.Tensor, *, scale: float) -> torch.Tensor:
    norms = matrix.norm(dim=1, keepdim=True)
    normalized = matrix / norms.clamp_min(torch.finfo(matrix.dtype).tiny)
    return torch.where(norms > 0, normalized * scale, torch.zeros_like(matrix))


def _spectral_norm_power(matrix: torch.Tensor, *, steps: int = 4) -> torch.Tensor:
    vector = torch.ones(
        (*matrix.shape[:-2], matrix.shape[-1], 1),
        device=matrix.device,
        dtype=matrix.dtype,
    )
    vector = vector / vector.norm(dim=-2, keepdim=True)
    for _ in range(steps):
        left = matrix @ vector
        left = left / left.norm(dim=-2, keepdim=True).clamp_min(torch.finfo(matrix.dtype).tiny)
        vector = matrix.mT @ left
        vector = vector / vector.norm(dim=-2, keepdim=True).clamp_min(
            torch.finfo(matrix.dtype).tiny
        )
    return (matrix @ vector).norm(dim=(-2, -1))


@runtime_checkable
class WeightGeometry(Protocol):
    @property
    def name(self) -> str: ...

    def dualize(self, gradient: torch.Tensor) -> torch.Tensor: ...

    def project(self, weight: torch.Tensor) -> torch.Tensor: ...

    def initialize(self, weight: torch.Tensor) -> torch.Tensor: ...

    def spectral_norm(self, tensor: torch.Tensor) -> torch.Tensor: ...

    def orthogonality_residual(self, tensor: torch.Tensor) -> torch.Tensor: ...

    def boundary_saturation_fraction(self, tensor: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class MatrixGeometry:
    name: str = "linear"

    @staticmethod
    def _scale(matrix: torch.Tensor) -> float:
        return math.sqrt(matrix.shape[-2] / matrix.shape[-1])

    def dualize(self, gradient: torch.Tensor) -> torch.Tensor:
        return _polar_newton_schulz(gradient) * self._scale(gradient)

    def project(self, weight: torch.Tensor) -> torch.Tensor:
        return _polar_newton_schulz(weight) * self._scale(weight)

    def initialize(self, weight: torch.Tensor) -> torch.Tensor:
        return self.project(torch.randn_like(weight))

    def spectral_norm(self, tensor: torch.Tensor) -> torch.Tensor:
        return _spectral_norm_power(tensor)

    def orthogonality_residual(self, tensor: torch.Tensor) -> torch.Tensor:
        q = tensor / self._scale(tensor)
        gram = q @ q.mT if q.shape[-2] <= q.shape[-1] else q.mT @ q
        identity = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype)
        return (gram - identity).norm(dim=(-2, -1)) / math.sqrt(gram.shape[-1])

    def boundary_saturation_fraction(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.zeros((), device=tensor.device, dtype=tensor.dtype)


@dataclass(frozen=True)
class ReadoutMatrixGeometry(MatrixGeometry):
    """Unit-spectral-norm geometry for a semantic scalar/vector readout."""

    name: str = "readout_linear"

    @staticmethod
    def _scale(matrix: torch.Tensor) -> float:
        # The output gain is a separate semantic parameter.  Keeping the
        # direction at unit norm avoids the sqrt(out/in) shrinkage of a
        # regular hidden linear layer when out=1.
        return 1.0


@dataclass(frozen=True)
class EmbeddingGeometry:
    embedding_dim: int
    name: str = "embedding"

    @property
    def scale(self) -> float:
        return math.sqrt(self.embedding_dim)

    def dualize(self, gradient: torch.Tensor) -> torch.Tensor:
        return _row_normalize(gradient, scale=self.scale)

    def project(self, weight: torch.Tensor) -> torch.Tensor:
        return _row_normalize(weight, scale=self.scale)

    def initialize(self, weight: torch.Tensor) -> torch.Tensor:
        return self.project(torch.randn_like(weight))

    def spectral_norm(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.norm(dim=1).max()

    def orthogonality_residual(self, tensor: torch.Tensor) -> torch.Tensor:
        active = tensor.norm(dim=1) > 0
        if not bool(active.any().item()):
            return torch.zeros((), device=tensor.device, dtype=tensor.dtype)
        return (tensor[active].norm(dim=1) / self.scale - 1.0).abs().mean()

    def boundary_saturation_fraction(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.zeros((), device=tensor.device, dtype=tensor.dtype)


@dataclass(frozen=True)
class BoundedRMSVectorGeometry:
    """RMS geometry for bias and normalization shifts, bounded in an RMS ball."""

    radius: float = DEFAULT_BOUND_RADIUS
    name: str = "bounded_rms_vector"

    def __post_init__(self) -> None:
        _validate_positive_finite(self.radius, name="radius")

    def dualize(self, gradient: torch.Tensor, *, dim: int | None = None) -> torch.Tensor:
        rms = gradient.square().mean(dim=dim, keepdim=True).sqrt()
        normalized = gradient / rms.clamp_min(torch.finfo(gradient.dtype).tiny)
        return torch.where(rms > 0, normalized, torch.zeros_like(gradient))

    def project(self, weight: torch.Tensor, *, dim: int | None = None) -> torch.Tensor:
        rms = weight.square().mean(dim=dim, keepdim=True).sqrt()
        scale = self.radius / rms.clamp_min(torch.finfo(weight.dtype).tiny)
        return weight * scale.clamp(max=1.0)

    def initialize(self, weight: torch.Tensor) -> torch.Tensor:
        return self.project(weight)

    def spectral_norm(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.square().mean().sqrt()

    def orthogonality_residual(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.zeros((), device=tensor.device, dtype=tensor.dtype)

    def boundary_saturation_fraction(self, tensor: torch.Tensor) -> torch.Tensor:
        rms = tensor.square().mean().sqrt()
        return (rms >= self.radius * (1.0 - 1e-6)).to(tensor.dtype)


@dataclass(frozen=True)
class BoundedDiagonalGeometry:
    """L-infinity geometry for gains and elementwise residual gates."""

    radius: float = DEFAULT_BOUND_RADIUS
    center: float = 0.0
    name: str = "bounded_diagonal"

    def __post_init__(self) -> None:
        _validate_positive_finite(self.radius, name="radius")
        if not math.isfinite(self.center):
            raise ValueError(f"center must be finite, got {self.center}")

    def dualize(self, gradient: torch.Tensor) -> torch.Tensor:
        return gradient.sign() * min(1.0, self.radius)

    def project(self, weight: torch.Tensor) -> torch.Tensor:
        return weight.clamp(min=self.center - self.radius, max=self.center + self.radius)

    def initialize(self, weight: torch.Tensor) -> torch.Tensor:
        return self.project(weight)

    def spectral_norm(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.abs().max()

    def orthogonality_residual(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.zeros((), device=tensor.device, dtype=tensor.dtype)

    def boundary_saturation_fraction(self, tensor: torch.Tensor) -> torch.Tensor:
        distance = (tensor - self.center).abs()
        return (distance >= self.radius * (1.0 - 1e-6)).to(tensor.dtype).mean()


@dataclass(frozen=True)
class ConvKernelGeometry:
    groups: int
    out_channels: int
    depthwise: bool = False
    name: str = "conv"

    def _matrices(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim < 4:
            raise ValueError(f"convolution weight must contain OIHW, got {tuple(tensor.shape)}")
        batch_shape = tensor.shape[:-4]
        out_channels = tensor.shape[-4]
        if self.depthwise:
            return tensor.reshape(*batch_shape, out_channels, 1, -1)
        out_per_group = out_channels // self.groups
        return tensor.reshape(*batch_shape, self.groups, out_per_group, -1)

    def _restore(self, matrices: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        return matrices.reshape(reference.shape)

    def dualize(self, gradient: torch.Tensor) -> torch.Tensor:
        matrices = self._matrices(gradient)
        scale = math.sqrt(matrices.shape[-2] / matrices.shape[-1])
        dualized = _polar_newton_schulz(matrices) * scale
        return self._restore(dualized, gradient)

    def project(self, weight: torch.Tensor) -> torch.Tensor:
        matrices = self._matrices(weight)
        scale = math.sqrt(matrices.shape[-2] / matrices.shape[-1])
        projected = _polar_newton_schulz(matrices) * scale
        return self._restore(projected, weight)

    def initialize(self, weight: torch.Tensor) -> torch.Tensor:
        return self.project(torch.randn_like(weight))

    def spectral_norm(self, tensor: torch.Tensor) -> torch.Tensor:
        return _spectral_norm_power(self._matrices(tensor)).max()

    def orthogonality_residual(self, tensor: torch.Tensor) -> torch.Tensor:
        matrices = self._matrices(tensor)
        scale = math.sqrt(matrices.shape[-2] / matrices.shape[-1])
        q = matrices / scale
        gram = q @ q.mT if q.shape[-2] <= q.shape[-1] else q.mT @ q
        identity = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype)
        residual = (gram - identity).norm(dim=(-2, -1)) / math.sqrt(gram.shape[-1])
        return residual.mean()

    def boundary_saturation_fraction(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.zeros((), device=tensor.device, dtype=tensor.dtype)


@dataclass(frozen=True)
class ReadoutConvGeometry(ConvKernelGeometry):
    """Unit row/spectral geometry for a semantic convolutional readout."""

    name: str = "readout_conv"

    def dualize(self, gradient: torch.Tensor) -> torch.Tensor:
        matrices = self._matrices(gradient)
        dualized = _polar_newton_schulz(matrices)
        return self._restore(dualized, gradient)

    def project(self, weight: torch.Tensor) -> torch.Tensor:
        return self._restore(_polar_newton_schulz(self._matrices(weight)), weight)


class _ModularAtom:
    weight: nn.Parameter
    bias: nn.Parameter | None
    geometry: WeightGeometry

    def _init_modula_atom(self, *, geometry: WeightGeometry) -> None:
        self.geometry = geometry


class ModularLinear(_ModularAtom, nn.Linear):
    def __init__(
        self,
        *args: object,
        **kwargs: object,
    ) -> None:
        nn.Linear.__init__(self, *args, **kwargs)  # type: ignore[arg-type]
        self._init_modula_atom(geometry=MatrixGeometry())


class ModularReadoutLinear(_ModularAtom, nn.Linear):
    """Semantic readout with unit-norm direction and an explicit output gain."""

    def __init__(
        self,
        *args: object,
        gain_init: float = 1.0,
        **kwargs: object,
    ) -> None:
        nn.Linear.__init__(self, *args, **kwargs)  # type: ignore[arg-type]
        self._init_modula_atom(geometry=ReadoutMatrixGeometry())
        self.output_gain = nn.Parameter(torch.tensor(float(gain_init)))
        _mark_bounded_parameter(
            self,
            "output_gain",
            geometry=BoundedDiagonalGeometry(
                radius=(DEFAULT_READOUT_GAIN_MAX - DEFAULT_READOUT_GAIN_MIN) / 2.0,
                center=(DEFAULT_READOUT_GAIN_MAX + DEFAULT_READOUT_GAIN_MIN) / 2.0,
            ),
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, self.weight, self.bias) * self.output_gain


class ModularEmbedding(_ModularAtom, nn.Embedding):
    def __init__(
        self,
        *args: object,
        **kwargs: object,
    ) -> None:
        nn.Embedding.__init__(self, *args, **kwargs)  # type: ignore[arg-type]
        self._init_modula_atom(geometry=EmbeddingGeometry(self.embedding_dim))

    def forward_one_hot(self, one_hot: torch.Tensor) -> torch.Tensor:
        if one_hot.shape[-1] != self.num_embeddings:
            raise ValueError(
                f"one-hot width must be {self.num_embeddings}, got {one_hot.shape[-1]}"
            )
        return one_hot @ self.weight


class ModularConv2d(_ModularAtom, nn.Conv2d):
    def __init__(
        self,
        *args: object,
        **kwargs: object,
    ) -> None:
        nn.Conv2d.__init__(self, *args, **kwargs)  # type: ignore[arg-type]
        if (
            self.groups > 1
            and self.groups == self.in_channels
            and self.out_channels == self.in_channels
        ):
            raise ValueError("use ModularDepthwiseConv2d for depthwise convolution")
        self._init_modula_atom(
            geometry=ConvKernelGeometry(self.groups, self.out_channels),
        )


class ModularReadoutConv2d(_ModularAtom, nn.Conv2d):
    """Semantic convolutional readout with an explicit positive output gain."""

    def __init__(
        self,
        *args: object,
        gain_init: float = 1.0,
        **kwargs: object,
    ) -> None:
        nn.Conv2d.__init__(self, *args, **kwargs)  # type: ignore[arg-type]
        self._init_modula_atom(
            geometry=ReadoutConvGeometry(self.groups, self.out_channels),
        )
        self.output_gain = nn.Parameter(torch.tensor(float(gain_init)))
        _mark_bounded_parameter(
            self,
            "output_gain",
            geometry=BoundedDiagonalGeometry(
                radius=(DEFAULT_READOUT_GAIN_MAX - DEFAULT_READOUT_GAIN_MIN) / 2.0,
                center=(DEFAULT_READOUT_GAIN_MAX + DEFAULT_READOUT_GAIN_MIN) / 2.0,
            ),
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return (
            F.conv2d(
                input,
                self.weight,
                self.bias,
                self.stride,
                self.padding,
                self.dilation,
                self.groups,
            )
            * self.output_gain
        )


class ModularDepthwiseConv2d(_ModularAtom, nn.Conv2d):
    def __init__(
        self,
        channels: int,
        kernel_size: int | tuple[int, int],
        **kwargs: object,
    ) -> None:
        if "groups" in kwargs or "in_channels" in kwargs or "out_channels" in kwargs:
            raise ValueError("depthwise channels determine in_channels, out_channels and groups")
        nn.Conv2d.__init__(
            self,
            channels,
            channels,
            kernel_size,
            groups=channels,
            **kwargs,  # type: ignore[arg-type]
        )
        self._init_modula_atom(
            geometry=ConvKernelGeometry(channels, channels, depthwise=True, name="depthwise_conv"),
        )


class ModularResidual(nn.Module):
    def __init__(self, branch: nn.Module, *, branch_scale: float = 1.0) -> None:
        super().__init__()
        if not 0.0 < branch_scale <= 1.0:
            raise ValueError(f"branch_scale must be in (0, 1], got {branch_scale}")
        self.branch = branch
        self.branch_scale = branch_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (1.0 - self.branch_scale) * x + self.branch_scale * self.branch(x)


def _join_name(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


@dataclass(frozen=True)
class _DeclaredParameterGeometry:
    geometry: WeightGeometry


def _mark_bounded_parameter(
    module: nn.Module,
    parameter_name: str,
    *,
    geometry: WeightGeometry,
) -> None:
    parameter = module._parameters.get(parameter_name)
    if parameter is None:
        raise ValueError(f"module has no direct parameter named {parameter_name}")
    declarations = dict(getattr(module, "_modula_parameter_geometries", {}))
    declarations[parameter_name] = _DeclaredParameterGeometry(
        geometry=geometry,
    )
    object.__setattr__(module, "_modula_parameter_geometries", declarations)


def mark_bounded_rms_parameter(
    module: nn.Module,
    parameter_name: str,
    *,
    radius: float = DEFAULT_BOUND_RADIUS,
) -> None:
    """Classify a direct parameter as a bounded RMS vector."""

    _mark_bounded_parameter(
        module,
        parameter_name,
        geometry=BoundedRMSVectorGeometry(radius=radius),
    )


def mark_bounded_diagonal_parameter(
    module: nn.Module,
    parameter_name: str,
    *,
    radius: float = DEFAULT_BOUND_RADIUS,
    center: float = 0.0,
) -> None:
    """Classify a direct parameter as a bounded diagonal operator."""

    _mark_bounded_parameter(
        module,
        parameter_name,
        geometry=BoundedDiagonalGeometry(radius=radius, center=center),
    )


def _bounded_parameter_declarations(
    module: nn.Module,
) -> dict[str, _DeclaredParameterGeometry]:
    declarations: dict[str, _DeclaredParameterGeometry] = dict(
        getattr(module, "_modula_parameter_geometries", {})
    )
    bias = module._parameters.get("bias") if isinstance(module, _ModularAtom) else None
    if bias is not None and bias.requires_grad:
        declarations.setdefault(
            "bias",
            _DeclaredParameterGeometry(
                BoundedRMSVectorGeometry(radius=DEFAULT_VECTOR_RADIUS),
            ),
        )
    if isinstance(module, (nn.GroupNorm, nn.LayerNorm, nn.RMSNorm)):
        if module.weight is not None and module.weight.requires_grad:
            declarations.setdefault(
                "weight",
                _DeclaredParameterGeometry(
                    BoundedDiagonalGeometry(radius=DEFAULT_NORM_GAIN_RADIUS, center=1.0),
                ),
            )
        bias_param = getattr(module, "bias", None)
        if bias_param is not None and bias_param.requires_grad:
            declarations.setdefault(
                "bias",
                _DeclaredParameterGeometry(
                    BoundedRMSVectorGeometry(radius=DEFAULT_VECTOR_RADIUS),
                ),
            )
    return declarations


@dataclass(frozen=True)
class ModulaParameterSpec:
    name: str
    parameter: nn.Parameter
    role: str
    geometry: WeightGeometry | None


def build_modula_parameter_specs(model: nn.Module) -> tuple[ModulaParameterSpec, ...]:
    """Classify each trainable parameter once, without a connection graph."""
    canonical = {
        id(parameter): (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    classified: dict[int, ModulaParameterSpec] = {}

    def register(parameter: nn.Parameter, geometry: WeightGeometry, role: str) -> None:
        if not parameter.requires_grad:
            return
        name, _ = canonical[id(parameter)]
        previous = classified.get(id(parameter))
        if previous is not None:
            if previous.role != role or previous.geometry != geometry:
                raise ValueError(f"conflicting Modula geometries for shared parameter: {name}")
            return
        classified[id(parameter)] = ModulaParameterSpec(name, parameter, role, geometry)

    for module_name, module in model.named_modules():
        direct = dict(module.named_parameters(recurse=False))
        if isinstance(module, _ModularAtom):
            register(module.weight, module.geometry, "modular")
            direct.pop("weight", None)
        for name, declaration in _bounded_parameter_declarations(cast(nn.Module, module)).items():
            parameter = direct.pop(name, None)
            if parameter is None:
                raise ValueError(
                    "declared Modula parameter is not a direct parameter: "
                    f"{_join_name(module_name, name)}"
                )
            register(parameter, declaration.geometry, "bounded")
        remaining = [name for name, parameter in direct.items() if parameter.requires_grad]
        if remaining:
            qualified = [_join_name(module_name, name) for name in remaining]
            raise ValueError("unclassified trainable parameters: " + ", ".join(qualified))

    if classified.keys() != canonical.keys():
        missing = sorted(
            name for identity, (name, _) in canonical.items() if identity not in classified
        )
        raise ValueError(f"parameter classification mismatch: missing={missing}")
    return tuple(sorted(classified.values(), key=lambda spec: spec.name))
