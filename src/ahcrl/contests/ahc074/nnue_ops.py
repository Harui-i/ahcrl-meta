"""Sparse NNUE autograd and inference-only incremental GPU update kernels."""

from __future__ import annotations

from typing import Any, no_type_check

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .encoder import TARGET_FEATURE_INDEX

# constexpr annotations are Triton IR, not Python runtime types. Kernel bodies
# must stay outside the test suite's jaxtyping import instrumentation.
jit: Any = triton.jit


@jit
@no_type_check
def _sum_rows(
    W,
    Indices,
    Out,
    WIDTH: tl.constexpr,
    FEATURES: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    row = tl.program_id(0)
    f = tl.arange(0, BLOCK_F)
    d = tl.arange(0, BLOCK_D)
    ids = tl.load(Indices + row * FEATURES + f, f < FEATURES, 0)
    values = tl.load(
        W + ids[:, None] * WIDTH + d[None, :], (f[:, None] < FEATURES) & (d[None, :] < WIDTH), 0
    )
    tl.store(Out + row * WIDTH + d, tl.sum(values.to(tl.float32), 0), d < WIDTH)


@jit
@no_type_check
def _sum_backward(
    Grad,
    Indices,
    GradW,
    WIDTH: tl.constexpr,
    FEATURES: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    row = tl.program_id(0)
    f = tl.arange(0, BLOCK_F)
    d = tl.arange(0, BLOCK_D)
    ids = tl.load(Indices + row * FEATURES + f, f < FEATURES, 0)
    grad = tl.load(Grad + row * WIDTH + d, d < WIDTH, 0)
    tl.atomic_add(
        GradW + ids[:, None] * WIDTH + d[None, :],
        grad[None, :],
        (f[:, None] < FEATURES) & (d[None, :] < WIDTH) & (grad[None, :] != 0),
        sem="relaxed",
    )


class _SparseSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, weight: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        width, features = weight.shape[1], indices.shape[-1]
        flat = indices.reshape(-1, features).contiguous()
        output = torch.empty((*indices.shape[:-1], width), device=weight.device, dtype=weight.dtype)
        _sum_rows[(flat.shape[0],)](
            weight,
            flat,
            output,
            width,
            features,
            triton.next_power_of_2(width),
            triton.next_power_of_2(features),
        )
        ctx.save_for_backward(flat)
        ctx.weight_shape = weight.shape
        return output

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor):
        (indices,) = ctx.saved_tensors
        width, features = ctx.weight_shape[1], indices.shape[-1]
        gradient = gradient.contiguous()
        output = torch.zeros(ctx.weight_shape, dtype=gradient.dtype, device=gradient.device)
        _sum_backward[(indices.shape[0],)](
            gradient,
            indices,
            output,
            width,
            features,
            triton.next_power_of_2(width),
            triton.next_power_of_2(features),
        )
        return output, None


def embedding_sum(weight: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    if weight.is_cuda:
        return _SparseSum.apply(weight, indices)
    return F.embedding(indices, weight).sum(-2)


@jit
@no_type_check
def _update_cache(
    W,
    P,
    PBias,
    R,
    RBias,
    Gain,
    NewIDs,
    OldIDs,
    Acc,
    Hidden,
    Outputs,
    WIDTH: tl.constexpr,
    HIDDEN: tl.constexpr,
    FEATURES: tl.constexpr,
    TARGET_INDEX: tl.constexpr,
    OUT: tl.constexpr,
    SCALE: tl.constexpr,
    RESET: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    f = tl.arange(0, 32)
    new = tl.load(NewIDs + row * FEATURES + f, f < FEATURES, 0)
    old = tl.load(OldIDs + row * FEATURES + f, f < FEATURES, 0)
    changed = tl.sum(((new != old) & (f < FEATURES)).to(tl.int32), 0) != 0
    if changed or RESET:
        refresh = RESET or (tl.sum(((new != old) & (f == TARGET_INDEX)).to(tl.int32), 0) != 0)
        d = tl.arange(0, BLOCK_D)
        if refresh:
            values = tl.load(
                W + new[:, None] * WIDTH + d[None, :],
                (f[:, None] < FEATURES) & (d[None, :] < WIDTH),
                0,
            )
            accumulator = tl.sum(values.to(tl.float32), 0)
        else:
            e = tl.arange(0, 32)
            before = tl.load(OldIDs + row * FEATURES + e, e < FEATURES, -1)
            after = tl.load(NewIDs + row * FEATURES + e, e < FEATURES, -2)
            equal = (
                (before[:, None] == after[None, :])
                & (e[:, None] < FEATURES)
                & (e[None, :] < FEATURES)
            )
            removed = (tl.sum(equal.to(tl.int32), 1) == 0) & (e < FEATURES)
            added = (tl.sum(equal.to(tl.int32), 0) == 0) & (e < FEATURES)
            old_values = tl.load(
                W + before[:, None] * WIDTH + d[None, :], removed[:, None] & (d[None, :] < WIDTH), 0
            )
            new_values = tl.load(
                W + after[:, None] * WIDTH + d[None, :], added[:, None] & (d[None, :] < WIDTH), 0
            )
            accumulator = tl.load(Acc + row * WIDTH + d, d < WIDTH, 0)
            accumulator += tl.sum(new_values.to(tl.float32), 0) - tl.sum(
                old_values.to(tl.float32), 0
            )
        tl.store(Acc + row * WIDTH + d, accumulator, d < WIDTH)
        x = tl.minimum(tl.maximum(accumulator * SCALE, 0.0), 1.0)
        h = tl.arange(0, BLOCK_H)
        projection = tl.load(
            P + h[:, None] * WIDTH + d[None, :], (h[:, None] < HIDDEN) & (d[None, :] < WIDTH), 0
        )
        bias = tl.load(PBias + h, h < HIDDEN, 0)
        hidden = tl.maximum(tl.sum(projection * x[None, :], 1) + bias, 0.0)
        tl.store(Hidden + row * HIDDEN + h, hidden, h < HIDDEN)
        if OUT > 0:
            a = tl.arange(0, 256)
            readout = tl.load(
                R + a[:, None] * HIDDEN + h[None, :], (a[:, None] < OUT) & (h[None, :] < HIDDEN), 0
            )
            readout_bias = tl.load(RBias + a, a < OUT, 0)
            score = (tl.sum(readout * hidden[None, :], 1) + readout_bias) * tl.load(Gain)
            tl.store(Outputs + row * OUT + a, score, a < OUT)
        tl.store(OldIDs + row * FEATURES + f, new, f < FEATURES)


def update_gpu_cache(tower, readout, ids, previous, accumulator, hidden, outputs, reset):
    width, hidden_dim = accumulator.shape[-1], hidden.shape[-1]
    output_dim = 0 if readout is None else outputs.shape[-1]
    dummy = accumulator
    _update_cache[(ids.numel() // ids.shape[-1],)](
        tower.embedding.weight,
        tower.projection.weight,
        tower.projection.bias,
        dummy if readout is None else readout.weight,
        dummy if readout is None else readout.bias,
        dummy if readout is None else readout.output_gain,
        ids,
        previous,
        accumulator,
        hidden,
        outputs,
        width,
        hidden_dim,
        ids.shape[-1],
        TARGET_FEATURE_INDEX,
        output_dim,
        tower.scale,
        reset,
        triton.next_power_of_2(width),
        triton.next_power_of_2(hidden_dim),
    )
