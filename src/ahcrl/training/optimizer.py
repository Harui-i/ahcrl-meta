"""Shared fp32 master weights and architecture-aware optimizers."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

import torch
from torch import nn

from ahcrl.nn.modula import (
    BoundedDiagonalGeometry,
    BoundedRMSVectorGeometry,
    ConvKernelGeometry,
    MatrixGeometry,
    ModulaParameterSpec,
    build_modula_parameter_specs,
)

MODULA_OPTIMIZER_FORMAT_VERSION = 6
_BOUNDED_BETA1 = 0.9
_BOUNDED_BETA2 = 0.999
_BOUNDED_EPSILON = 1e-8


@runtime_checkable
class OptimizerLike(Protocol):
    def zero_grad(self, set_to_none: bool = True) -> None: ...

    def step(self) -> Any: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state_dict: dict[str, Any]) -> None: ...


class FP32MasterWeights:
    """Keep named fp32 optimizer parameters synchronized with a model."""

    def __init__(self, model: nn.Module) -> None:
        named = [
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        self.names = [name for name, _ in named]
        self.model_parameters = [parameter for _, parameter in named]
        self.parameters = [
            nn.Parameter(parameter.detach().float().clone()) for parameter in self.model_parameters
        ]

    def named_parameters(self) -> tuple[tuple[str, nn.Parameter], ...]:
        return tuple(zip(self.names, self.parameters, strict=True))

    @torch.no_grad()
    def copy_model_to_master(self) -> None:
        for model_parameter, master_parameter in zip(
            self.model_parameters, self.parameters, strict=True
        ):
            master_parameter.copy_(model_parameter.float())

    @torch.no_grad()
    def copy_master_to_model(self) -> None:
        # foreach_copy also casts fp32 masters into the model dtype without
        # allocating one temporary tensor and launching one kernel per weight.
        torch._foreach_copy_(tuple(self.model_parameters), tuple(self.parameters))  # pyright: ignore[reportPrivateImportUsage]

    def copy_gradients_from_model(self) -> None:
        destinations: list[torch.Tensor] = []
        sources: list[torch.Tensor] = []
        for model_parameter, master_parameter in zip(
            self.model_parameters, self.parameters, strict=True
        ):
            model_gradient = model_parameter.grad
            if model_gradient is None:
                master_parameter.grad = None
            else:
                if master_parameter.grad is None:
                    master_parameter.grad = torch.empty_like(master_parameter)
                destinations.append(master_parameter.grad)
                sources.append(model_gradient.detach())
        if destinations:
            torch._foreach_copy_(destinations, sources)  # pyright: ignore[reportPrivateImportUsage]

    def first_nonfinite_gradient(self) -> str | None:
        for name, parameter in self.named_parameters():
            if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all().item()):
                return name
        return None

    def state_dict(self) -> dict[str, Any]:
        return {
            "names": list(self.names),
            "parameters": [parameter.detach().cpu().clone() for parameter in self.parameters],
        }

    @torch.no_grad()
    def load_state_dict(self, state: Mapping[str, Any] | list[torch.Tensor]) -> None:
        # The list form keeps existing AdamW checkpoints resumable.
        if isinstance(state, list):
            saved_names = self.names
            saved_parameters = state
        else:
            saved_names = state.get("names")
            saved_parameters = state.get("parameters")
        if saved_names != self.names:
            raise ValueError("master weight parameter names mismatch")
        if not isinstance(saved_parameters, list) or len(saved_parameters) != len(self.parameters):
            raise ValueError("master weight count mismatch")
        for parameter, saved in zip(self.parameters, saved_parameters, strict=True):
            if not isinstance(saved, torch.Tensor):
                raise ValueError("master weight state must contain tensors")
            parameter.copy_(saved.to(device=parameter.device, dtype=torch.float32))


class HybridModularOptimizer:
    """Polar matrix updates plus Adam-preconditioned bounded affine updates."""

    def __init__(
        self,
        specs: tuple[ModulaParameterSpec, ...],
        master_parameters: Mapping[str, nn.Parameter],
        *,
        lr: float,
        weight_decay: float,
        momentum: float,
        nesterov: bool,
        project: bool,
        diagnostics_interval: int,
    ) -> None:
        if lr <= 0 or not math.isfinite(lr):
            raise ValueError("lr must be finite and positive")
        if weight_decay < 0 or not math.isfinite(weight_decay):
            raise ValueError("weight_decay must be finite and non-negative")
        if not 0 <= momentum < 1:
            raise ValueError("momentum must be in [0, 1)")
        self.specs = specs
        self.parameters_by_name = dict(master_parameters)
        expected = {spec.name for spec in specs}
        if expected != set(self.parameters_by_name):
            raise ValueError("master parameters do not match Modula parameter specifications")
        self.lr = lr
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.nesterov = nesterov
        self.project_enabled = project
        if diagnostics_interval <= 0:
            raise ValueError("diagnostics_interval must be positive")
        self.diagnostics_interval = diagnostics_interval
        self.step_count = 0
        self.momentum_buffers: dict[str, torch.Tensor] = {}
        self.bounded_first_moments: dict[str, torch.Tensor] = {}
        self.bounded_second_moments: dict[str, torch.Tensor] = {}
        self.bounded_steps: dict[str, int] = {}
        self.last_metrics: dict[str, float] = {}
        # Kept separately from diagnostic metrics so projection timing is
        # available on every step, not only on diagnostics_interval steps.
        self.last_timing: dict[str, float] = {}
        self._gradients_validated = False
        self._cuda_graph_enabled = False
        self._modular_cuda_graph: torch.cuda.CUDAGraph | None = None
        self._modular_graph_gradients: dict[str, torch.Tensor] = {}
        self._modular_graph_neg_lr: torch.Tensor | None = None
        self._modular_graph_decay: torch.Tensor | None = None

    def enable_cuda_graph(self) -> None:
        """Use CUDA graph replay for non-diagnostic modular updates on CUDA."""

        if any(parameter.device.type != "cuda" for parameter in self.parameters_by_name.values()):
            raise ValueError("CUDA graph updates require CUDA parameters")
        self._cuda_graph_enabled = True

    def _modular_direction(self, gradient: torch.Tensor, buffer: torch.Tensor) -> torch.Tensor:
        """Accumulate EMA momentum and optionally use its Nesterov lookahead."""
        buffer.mul_(self.momentum).add_(gradient, alpha=1.0 - self.momentum)
        if self.nesterov:
            return gradient.mul(1.0 - self.momentum).add(buffer, alpha=self.momentum)
        return buffer

    def _apply_modular_graph_updates(self) -> None:
        assert self._modular_graph_neg_lr is not None
        neg_lr = self._modular_graph_neg_lr
        decay = self._modular_graph_decay
        groups: dict[
            tuple[MatrixGeometry | ConvKernelGeometry, torch.Size, torch.dtype, torch.device],
            list[ModulaParameterSpec],
        ] = defaultdict(list)
        for spec in self.specs:
            if spec.role != "modular" or spec.geometry is None:
                continue
            parameter = self.parameters_by_name[spec.name]
            gradient = self._modular_graph_gradients.get(spec.name)
            buffer = self.momentum_buffers.get(spec.name)
            if gradient is None or buffer is None:
                continue
            if isinstance(spec.geometry, (MatrixGeometry, ConvKernelGeometry)):
                key = (spec.geometry, parameter.shape, parameter.dtype, parameter.device)
                groups[key].append(spec)
                continue
            direction = self._modular_direction(gradient, buffer)
            dualized = spec.geometry.dualize(direction)
            if decay is not None:
                parameter.mul_(decay)
            parameter.addcmul_(dualized, neg_lr)
            if self.project_enabled:
                parameter.copy_(spec.geometry.project(parameter))

        for (geometry, _, _, _), specs in groups.items():
            names = [spec.name for spec in specs]
            parameters: list[torch.Tensor] = [self.parameters_by_name[name] for name in names]
            gradients = [self._modular_graph_gradients[name] for name in names]
            buffers = [self.momentum_buffers[name] for name in names]
            if len(specs) == 1:
                weight, gradient, momentum = parameters[0], gradients[0], buffers[0]
            else:
                weight = torch.stack(parameters)
                gradient = torch.stack(gradients)
                momentum = torch.stack(buffers)
            direction = self._modular_direction(gradient, momentum)
            dualized = geometry.dualize(direction)
            if decay is not None:
                weight.mul_(decay)
            weight.addcmul_(dualized, neg_lr)
            if self.project_enabled:
                weight.copy_(geometry.project(weight))
            if len(specs) > 1:
                torch._foreach_copy_(parameters, weight.unbind())  # pyright: ignore[reportPrivateImportUsage]
                torch._foreach_copy_(buffers, momentum.unbind())  # pyright: ignore[reportPrivateImportUsage]

    def _step_modular_cuda_graph(self) -> bool:
        active_specs = [
            spec
            for spec in self.specs
            if spec.role == "modular"
            and spec.geometry is not None
            and self.parameters_by_name[spec.name].grad is not None
        ]
        active_names = {spec.name for spec in active_specs}
        if not active_specs:
            return False
        if self._modular_cuda_graph is not None and active_names != set(
            self._modular_graph_gradients
        ):
            self._modular_cuda_graph = None
            self._modular_graph_gradients.clear()
            self._modular_graph_neg_lr = None
            self._modular_graph_decay = None
        if self._modular_cuda_graph is None:
            first_param = self.parameters_by_name[active_specs[0].name]
            self._modular_graph_neg_lr = torch.tensor(
                -self.lr, device=first_param.device, dtype=first_param.dtype
            )
            self._modular_graph_decay = (
                torch.tensor(
                    1.0 - self.lr * self.weight_decay,
                    device=first_param.device,
                    dtype=first_param.dtype,
                )
                if self.weight_decay != 0.0
                else None
            )
            self._modular_graph_gradients = {}
            for spec in active_specs:
                gradient = self.parameters_by_name[spec.name].grad
                assert gradient is not None
                self._modular_graph_gradients[spec.name] = gradient
                # Parameters can receive their first gradient after critic-only
                # warmup, on a step that captures rather than runs eagerly.
                if spec.name not in self.momentum_buffers:
                    self.momentum_buffers[spec.name] = torch.zeros_like(
                        self.parameters_by_name[spec.name]
                    )
            snapshots = [
                (self.parameters_by_name[spec.name], self.parameters_by_name[spec.name].clone())
                for spec in active_specs
            ] + [
                (self.momentum_buffers[spec.name], self.momentum_buffers[spec.name].clone())
                for spec in active_specs
            ]
            torch.cuda.synchronize()
            warmup_stream = torch.cuda.Stream()
            warmup_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warmup_stream):
                self._apply_modular_graph_updates()
            torch.cuda.current_stream().wait_stream(warmup_stream)
            torch.cuda.synchronize()
            with torch.no_grad():
                for destination, snapshot in snapshots:
                    destination.copy_(snapshot)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._apply_modular_graph_updates()
            # Capture executes the update as well. Restore before replay so
            # this optimizer step advances weights and momentum exactly once.
            for destination, snapshot in snapshots:
                destination.copy_(snapshot)
            self._modular_cuda_graph = graph
            graph.replay()
            return True

        assert self._modular_graph_neg_lr is not None
        self._modular_graph_neg_lr.fill_(-self.lr)
        if self._modular_graph_decay is not None:
            self._modular_graph_decay.fill_(1.0 - self.lr * self.weight_decay)
        for spec in active_specs:
            gradient = self.parameters_by_name[spec.name].grad
            assert gradient is not None
            captured_gradient = self._modular_graph_gradients[spec.name]
            if gradient is not captured_gradient:
                captured_gradient.copy_(gradient)
        self._modular_cuda_graph.replay()
        return True

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._gradients_validated = False
        for parameter in self.parameters_by_name.values():
            if set_to_none:
                parameter.grad = None
            elif parameter.grad is not None:
                parameter.grad.zero_()

    def validate_gradients(self) -> float:
        gradients = [
            parameter.grad
            for parameter in self.parameters_by_name.values()
            if parameter.grad is not None
        ]
        if not gradients:
            self._gradients_validated = True
            return 0.0
        norms = torch._foreach_norm(gradients)  # pyright: ignore[reportPrivateImportUsage]
        total = torch.linalg.vector_norm(torch.stack(norms))
        total_value = float(total.item())
        if not math.isfinite(total_value):
            for name, parameter in self.parameters_by_name.items():
                if parameter.grad is not None and not bool(
                    torch.isfinite(parameter.grad).all().item()
                ):
                    raise FloatingPointError(f"non-finite gradient at {name}")
            raise FloatingPointError("non-finite aggregate gradient norm")
        self._gradients_validated = True
        return total_value

    @torch.no_grad()
    def initialize_modular_parameters(self) -> None:
        for spec in self.specs:
            if spec.geometry is None:
                continue
            parameter = self.parameters_by_name[spec.name]
            parameter.copy_(spec.geometry.initialize(parameter))

    def _step_bounded_batches(
        self,
        groups: dict[
            tuple[
                BoundedDiagonalGeometry | BoundedRMSVectorGeometry,
                torch.Size,
                torch.dtype,
                torch.device,
            ],
            list[tuple[str, nn.Parameter, torch.Tensor]],
        ],
    ) -> tuple[float, float]:
        dualize_seconds = 0.0
        project_seconds = 0.0
        for (geometry, _, _, _), entries in groups.items():
            names, parameters, gradients = zip(*entries, strict=True)
            firsts = [self.bounded_first_moments[name] for name in names]
            seconds = [self.bounded_second_moments[name] for name in names]
            steps = [self.bounded_steps[name] for name in names]
            gradient = torch.stack(gradients).flatten(1)
            first = torch.stack(firsts).flatten(1)
            second = torch.stack(seconds).flatten(1)
            first.lerp_(gradient, 1.0 - _BOUNDED_BETA1)
            second.mul_(_BOUNDED_BETA2).addcmul_(gradient, gradient, value=1.0 - _BOUNDED_BETA2)
            if all(step == steps[0] for step in steps):
                first_hat = first / (1.0 - _BOUNDED_BETA1 ** steps[0])
                second_hat = second / (1.0 - _BOUNDED_BETA2 ** steps[0])
            else:
                first_scale = first.new_tensor([1.0 - _BOUNDED_BETA1**step for step in steps])
                second_scale = second.new_tensor([1.0 - _BOUNDED_BETA2**step for step in steps])
                first_hat = first / first_scale[:, None]
                second_hat = second / second_scale[:, None]
            direction = first_hat / (second_hat.sqrt() + _BOUNDED_EPSILON)
            started = time.perf_counter()
            if isinstance(geometry, BoundedRMSVectorGeometry):
                dualized = geometry.dualize(direction, dim=1)
            else:
                dualized = geometry.dualize(direction)
            dualize_seconds += time.perf_counter() - started
            weight = torch.stack(parameters).flatten(1).add_(dualized, alpha=-self.lr)
            started = time.perf_counter()
            if isinstance(geometry, BoundedRMSVectorGeometry):
                projected = geometry.project(weight, dim=1)
            else:
                projected = geometry.project(weight)
            project_seconds += time.perf_counter() - started
            for destinations, batch in (
                (firsts, first),
                (seconds, second),
                (parameters, projected),
            ):
                sources = batch.reshape(len(entries), *parameters[0].shape).unbind()
                torch._foreach_copy_(destinations, sources)  # pyright: ignore[reportPrivateImportUsage]
        return dualize_seconds, project_seconds

    @torch.no_grad()
    def step(self) -> None:
        if not self._gradients_validated:
            self.validate_gradients()
        collect_diagnostics = self.step_count % self.diagnostics_interval == 0
        started = time.perf_counter()
        totals: dict[str, float] = {}
        counts: dict[str, int] = {}
        dualize_seconds = 0.0
        project_seconds = 0.0
        bounded_parameters: list[tuple[str, nn.Parameter]] = []
        modular_cuda_graph_updated = (
            self._step_modular_cuda_graph()
            if self._cuda_graph_enabled and not collect_diagnostics
            else False
        )
        for spec in self.specs:
            if spec.role != "modular" or spec.geometry is None:
                continue
            if modular_cuda_graph_updated:
                continue
            parameter = self.parameters_by_name[spec.name]
            gradient = parameter.grad
            if gradient is None:
                continue
            buffer = self.momentum_buffers.get(spec.name)
            if buffer is None:
                buffer = torch.zeros_like(parameter)
                self.momentum_buffers[spec.name] = buffer
            direction = self._modular_direction(gradient, buffer)
            dualize_started = time.perf_counter()
            dualized = spec.geometry.dualize(direction)
            dualize_seconds += time.perf_counter() - dualize_started
            parameter.mul_(1.0 - self.lr * self.weight_decay).add_(dualized, alpha=-self.lr)
            projection_displacement_rms = 0.0
            if self.project_enabled:
                before_projection = parameter.clone() if collect_diagnostics else None
                projection_started = time.perf_counter()
                parameter.copy_(spec.geometry.project(parameter))
                project_seconds += time.perf_counter() - projection_started
                if collect_diagnostics:
                    assert before_projection is not None
                    projection_displacement_rms = float(
                        (parameter - before_projection).square().mean().sqrt().item()
                    )
            if not collect_diagnostics:
                continue
            geometry = spec.geometry.name
            update = self.lr * dualized
            parameter_rms = float(parameter.square().mean().sqrt().item())
            update_rms = float(update.square().mean().sqrt().item())
            values = {
                "raw_grad_rms": float(gradient.square().mean().sqrt().item()),
                "update_rms": update_rms,
                "update_spectral_norm": float(spec.geometry.spectral_norm(update).item()),
                "parameter_rms": parameter_rms,
                "parameter_natural_norm": float(spec.geometry.spectral_norm(parameter).item()),
                "parameter_max_abs": float(parameter.abs().max().item()),
                "update_parameter_ratio": update_rms
                / max(parameter_rms, torch.finfo(parameter.dtype).tiny),
                "orthogonality_residual": float(
                    spec.geometry.orthogonality_residual(parameter).item()
                ),
                "projection_displacement_rms": projection_displacement_rms,
                "boundary_saturation_fraction": float(
                    spec.geometry.boundary_saturation_fraction(parameter).item()
                ),
            }
            for key, value in values.items():
                metric = f"optimizer/{geometry}/{key}"
                totals[metric] = totals.get(metric, 0.0) + value
            counts[geometry] = counts.get(geometry, 0) + 1

        bounded_groups: dict[
            tuple[
                BoundedDiagonalGeometry | BoundedRMSVectorGeometry,
                torch.Size,
                torch.dtype,
                torch.device,
            ],
            list[tuple[str, nn.Parameter, torch.Tensor]],
        ] = defaultdict(list)
        for spec in self.specs:
            if spec.role != "bounded" or spec.geometry is None:
                continue
            parameter = self.parameters_by_name[spec.name]
            gradient = parameter.grad
            if gradient is None:
                continue
            first = self.bounded_first_moments.get(spec.name)
            second = self.bounded_second_moments.get(spec.name)
            if first is None or second is None:
                first = torch.zeros_like(parameter)
                second = torch.zeros_like(parameter)
                self.bounded_first_moments[spec.name] = first
                self.bounded_second_moments[spec.name] = second
            bounded_step = self.bounded_steps.get(spec.name, 0) + 1
            self.bounded_steps[spec.name] = bounded_step
            if (
                self._cuda_graph_enabled
                and not collect_diagnostics
                and parameter.ndim > 0
                and isinstance(spec.geometry, (BoundedRMSVectorGeometry, BoundedDiagonalGeometry))
            ):
                key = (spec.geometry, parameter.shape, parameter.dtype, parameter.device)
                bounded_groups[key].append((spec.name, parameter, gradient))
                bounded_parameters.append((spec.name, parameter))
                continue
            first.lerp_(gradient, 1.0 - _BOUNDED_BETA1)
            second.mul_(_BOUNDED_BETA2).addcmul_(gradient, gradient, value=1.0 - _BOUNDED_BETA2)
            first_hat = first / (1.0 - _BOUNDED_BETA1**bounded_step)
            second_hat = second / (1.0 - _BOUNDED_BETA2**bounded_step)
            direction = first_hat / (second_hat.sqrt() + _BOUNDED_EPSILON)
            dualize_started = time.perf_counter()
            dualized = spec.geometry.dualize(direction)
            dualize_seconds += time.perf_counter() - dualize_started
            parameter.add_(dualized, alpha=-self.lr)
            before_projection = parameter.clone() if collect_diagnostics else None
            projection_started = time.perf_counter()
            parameter.copy_(spec.geometry.project(parameter))
            projection_displacement_rms = 0.0
            project_seconds += time.perf_counter() - projection_started
            if collect_diagnostics:
                assert before_projection is not None
                projection_displacement_rms = float(
                    (parameter - before_projection).square().mean().sqrt().item()
                )
            bounded_parameters.append((spec.name, parameter))
            if not collect_diagnostics:
                continue
            geometry = spec.geometry.name
            update = self.lr * dualized
            parameter_rms = float(parameter.square().mean().sqrt().item())
            update_rms = float(update.square().mean().sqrt().item())
            values = {
                "raw_grad_rms": float(gradient.square().mean().sqrt().item()),
                "update_rms": update_rms,
                "update_natural_norm": float(spec.geometry.spectral_norm(update).item()),
                "parameter_rms": parameter_rms,
                "parameter_natural_norm": float(spec.geometry.spectral_norm(parameter).item()),
                "parameter_max_abs": float(parameter.abs().max().item()),
                "update_parameter_ratio": update_rms
                / max(parameter_rms, torch.finfo(parameter.dtype).tiny),
                "projection_displacement_rms": projection_displacement_rms,
                "boundary_saturation_fraction": float(
                    spec.geometry.boundary_saturation_fraction(parameter).item()
                ),
            }
            for key, value in values.items():
                metric = f"optimizer/{geometry}/{key}"
                totals[metric] = totals.get(metric, 0.0) + value
            counts[geometry] = counts.get(geometry, 0) + 1

        if bounded_groups:
            batch_dualize, batch_project = self._step_bounded_batches(bounded_groups)
            dualize_seconds += batch_dualize
            project_seconds += batch_project

        bounded_finite = [torch.isfinite(parameter).all() for _, parameter in bounded_parameters]
        if bounded_finite and not bool(torch.stack(bounded_finite).all().item()):
            for name, parameter in bounded_parameters:
                if not bool(torch.isfinite(parameter).all().item()):
                    raise FloatingPointError(f"non-finite parameter after bounded update: {name}")
            raise FloatingPointError("non-finite bounded parameter after bounded update")

        self.last_timing = {
            "timing/optimizer_step_seconds": time.perf_counter() - started,
            "timing/optimizer_dualize_seconds": dualize_seconds,
            "timing/optimizer_project_seconds": project_seconds,
        }
        if collect_diagnostics:
            for geometry, count in counts.items():
                for metric in list(totals):
                    if metric.startswith(f"optimizer/{geometry}/"):
                        totals[metric] /= count
            elapsed = time.perf_counter() - started
            totals["timing/optimizer_seconds"] = elapsed
            totals["timing/dualize_seconds"] = dualize_seconds
            totals["timing/project_seconds"] = project_seconds
            self.last_metrics = totals
        self.step_count += 1
        self._gradients_validated = False

    def state_dict(self) -> dict[str, Any]:
        return {
            "format_version": MODULA_OPTIMIZER_FORMAT_VERSION,
            "optimizer_type": "modula",
            "names": [spec.name for spec in self.specs],
            "roles": [spec.role for spec in self.specs],
            "geometries": [
                None if spec.geometry is None else spec.geometry.name for spec in self.specs
            ],
            "step_count": self.step_count,
            "momentum_buffers": {
                name: buffer.detach().cpu().clone()
                for name, buffer in self.momentum_buffers.items()
            },
            "bounded_first_moments": {
                name: moment.detach().cpu().clone()
                for name, moment in self.bounded_first_moments.items()
            },
            "bounded_second_moments": {
                name: moment.detach().cpu().clone()
                for name, moment in self.bounded_second_moments.items()
            },
            "bounded_steps": dict(self.bounded_steps),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict.get("optimizer_type") != "modula":
            raise ValueError("cannot resume a non-Modula optimizer as Modula")
        if state_dict.get("format_version") != MODULA_OPTIMIZER_FORMAT_VERSION:
            raise ValueError("unsupported Modula optimizer state format")
        expected_names = [spec.name for spec in self.specs]
        expected_roles = [spec.role for spec in self.specs]
        expected_geometries = [
            None if spec.geometry is None else spec.geometry.name for spec in self.specs
        ]
        if state_dict.get("names") != expected_names:
            raise ValueError("Modula optimizer parameter names mismatch")
        if state_dict.get("roles") != expected_roles:
            raise ValueError("Modula optimizer parameter roles mismatch")
        if state_dict.get("geometries") != expected_geometries:
            raise ValueError("Modula optimizer geometries mismatch")
        self.step_count = int(state_dict.get("step_count", 0))
        buffers = state_dict.get("momentum_buffers")
        if not isinstance(buffers, dict):
            raise ValueError("Modula optimizer momentum state must be an object")
        self.momentum_buffers = {
            name: saved.to(device=self.parameters_by_name[name].device, dtype=torch.float32)
            for name, saved in buffers.items()
        }
        bounded_names = {spec.name for spec in self.specs if spec.role == "bounded"}
        self.bounded_first_moments = self._load_bounded_moments(
            state_dict, key="bounded_first_moments", expected_names=bounded_names
        )
        self.bounded_second_moments = self._load_bounded_moments(
            state_dict, key="bounded_second_moments", expected_names=bounded_names
        )
        saved_steps = state_dict.get("bounded_steps")
        if not isinstance(saved_steps, dict) or not set(saved_steps) <= bounded_names:
            raise ValueError("invalid bounded geometry step state")
        self.bounded_steps = {}
        for name, step in saved_steps.items():
            if not isinstance(name, str) or not isinstance(step, int) or step <= 0:
                raise ValueError("invalid bounded geometry step entry")
            self.bounded_steps[name] = step
        state_names = set(self.bounded_steps)
        if (
            set(self.bounded_first_moments) != state_names
            or set(self.bounded_second_moments) != state_names
        ):
            raise ValueError("inconsistent bounded geometry optimizer state")

    def _load_bounded_moments(
        self, state_dict: Mapping[str, Any], *, key: str, expected_names: set[str]
    ) -> dict[str, torch.Tensor]:
        saved_moments = state_dict.get(key)
        if not isinstance(saved_moments, dict) or not set(saved_moments) <= expected_names:
            raise ValueError(f"invalid {key} state")
        loaded: dict[str, torch.Tensor] = {}
        for name, saved in saved_moments.items():
            if not isinstance(name, str) or not isinstance(saved, torch.Tensor):
                raise ValueError(f"invalid {key} entry")
            loaded[name] = saved.to(
                device=self.parameters_by_name[name].device, dtype=torch.float32
            )
        return loaded


def build_optimizer(
    *,
    model: nn.Module,
    master_weights: FP32MasterWeights,
    config: Mapping[str, Any],
) -> torch.optim.Optimizer | HybridModularOptimizer:
    optimizer_name = str(config["optimizer"])
    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            master_weights.parameters,
            lr=float(config["lr"]),
            weight_decay=float(config["weight_decay"]),
        )
    if optimizer_name != "modula":
        raise ValueError(f"unknown optimizer: {optimizer_name}")
    return HybridModularOptimizer(
        build_modula_parameter_specs(model),
        dict(master_weights.named_parameters()),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
        momentum=float(config["modula_momentum"]),
        nesterov=bool(config["modula_nesterov"]),
        project=bool(config["modula_project"]),
        diagnostics_interval=int(config["modula_diagnostics_interval"]),
    )


def optimizer_metrics(optimizer: OptimizerLike) -> dict[str, float]:
    if not isinstance(optimizer, HybridModularOptimizer):
        return {}
    return dict(optimizer.last_metrics) | dict(optimizer.last_timing)
