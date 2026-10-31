"""GPU NNUE scaling experiment, with validated Triton forward/backward kernels.

Untrained timing prototype. Policy quality and native-environment integration
are outside this experiment. Inputs come from actual fixed-paper teacher states.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from ahcrl.contests.ahc074.teacher_data import TeacherDataset

H = 256
M = 32
A = 144
G = 16
E = 10016
# Triton constexpr parameters are compile-time values, not Python argument types.
jit: Any = triton.jit


@jit
def feature_sum(
    W,
    Indices,
    Out,
    FEATURES: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    INTEGER: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.arange(0, WIDTH)
    f = tl.arange(0, 16)
    ids = tl.load(Indices + row * FEATURES + f, f < FEATURES, 0)
    value = tl.load(W + ids[:, None] * STRIDE + h[None, :], f[:, None] < FEATURES, 0)
    if INTEGER:
        value = value.to(tl.int32)
    else:
        value = value.to(tl.float32)
    total = tl.sum(value, 0)
    tl.store(Out + row * WIDTH + h, total)


@jit
def feature_backward(Grad, Indices, GradW, FEATURES: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    h = tl.arange(0, WIDTH)
    f = tl.arange(0, 16)
    ids = tl.load(Indices + row * FEATURES + f, f < FEATURES, 0)
    gradient = tl.load(Grad + row * WIDTH + h)
    tl.atomic_add(
        GradW + ids[:, None] * WIDTH + h[None, :],
        gradient[None, :],
        f[:, None] < FEATURES,
        sem="relaxed",
    )


class SparseSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, weights: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        out = torch.empty((len(indices), H), device=weights.device, dtype=weights.dtype)
        feature_sum[(len(indices),)](weights, indices, out, indices.shape[1], H, H, False)
        ctx.save_for_backward(indices)
        ctx.weight_shape = weights.shape
        return out

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor):
        (indices,) = ctx.saved_tensors
        grad = grad.contiguous()
        grad_weights = torch.zeros(ctx.weight_shape, device=grad.device, dtype=grad.dtype)
        feature_backward[(len(indices),)](grad, indices, grad_weights, indices.shape[1], H)
        return grad_weights, None


@jit
def fused_dirty(
    W,
    W1,
    W2,
    OldAcc,
    NewIndices,
    DeltaIds,
    DeltaSigns,
    Dirty,
    Refresh,
    Legal,
    OldScores,
    OldActions,
    NewAcc,
    Scores,
    Actions,
    WIDTH: tl.constexpr,
    HIDDEN: tl.constexpr,
    Packet,
    Batch: tl.constexpr,
    PACKED: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // 16
    g = row % 16
    if PACKED:
        dirty_bits = tl.load(Packet + b * 18 + 14)
        refresh_bits = tl.load(Packet + b * 18 + 15)
        moved_group = tl.load(Packet + b * 18 + 12)
        dirty = ((dirty_bits >> g) & 1) != 0
    else:
        dirty = tl.load(Dirty + row)
    if dirty:
        if PACKED:
            refresh = ((refresh_bits >> g) & 1) != 0
        else:
            refresh = tl.load(Refresh + row)
        h = tl.arange(0, WIDTH)
        if refresh:
            f_full = tl.arange(0, 16)
            if PACKED:
                gs = tl.arange(0, 16)
                earlier = tl.sum(tl.where(gs < g, (refresh_bits >> gs) & 1, 0), 0)
                prefix = tl.load(Packet + b * 18 + 16)
                ids_full = tl.load(
                    Packet + Batch * 18 + (prefix + earlier) * 14 + f_full, f_full < 14, 0
                )
            else:
                ids_full = tl.load(NewIndices + row * 14 + f_full, f_full < 14, 0)
            values_full = tl.load(
                W + ids_full[:, None] * WIDTH + h[None, :], f_full[:, None] < 14, 0
            ).to(tl.int32)
            acc = tl.sum(values_full, 0)
        else:
            b = row // 16
            f_delta = tl.arange(0, 8)
            if PACKED:
                ids_delta = tl.load(Packet + b * 18 + f_delta, f_delta < 6, 0)
                signs_delta = tl.load(Packet + b * 18 + 6 + f_delta, f_delta < 6, 0)
            else:
                ids_delta = tl.load(DeltaIds + b * 6 + f_delta, f_delta < 6, 0)
                signs_delta = tl.load(DeltaSigns + b * 6 + f_delta, f_delta < 6, 0)
            values_delta = tl.load(W + ids_delta[:, None] * WIDTH + h[None, :]).to(tl.int32)
            acc = tl.load(OldAcc + row * WIDTH + h) + tl.sum(values_delta * signs_delta[:, None], 0)
        tl.store(NewAcc + row * WIDTH + h, acc)
        x = tl.minimum(tl.maximum(acc.to(tl.float32) * (1.0 / 512), 0.0), 1.0)
        m = tl.arange(0, HIDDEN)
        w1 = tl.load(W1 + m[:, None] * WIDTH + h[None, :])
        hidden = tl.maximum(tl.sum(w1 * x[None, :], 1), 0.0)
        a = tl.arange(0, 256)
        w2 = tl.load(W2 + a[:, None] * HIDDEN + m[None, :], a[:, None] < 144, 0)
        scores = tl.sum(w2 * hidden[None, :], 1)
        legal = tl.load(Legal + row * 12 + a // 12, a < 144, 0)
        if PACKED:
            legal_bits = tl.load(Packet + b * 18 + 13)
            legal = tl.where(g == moved_group, ((legal_bits >> (a // 12)) & 1) != 0, legal)
        scores = tl.where((a < 144) & legal, scores, -float("inf"))
        best = tl.max(scores, 0)
        action = tl.min(tl.where(scores == best, a, 2147483647), 0)
        tl.store(Scores + row, best)
        tl.store(Actions + row, action)
    else:
        tl.store(Scores + row, tl.load(OldScores + row))
        tl.store(Actions + row, tl.load(OldActions + row))


@jit
def choose_groups(Scores, Actions, Out):
    b = tl.program_id(0)
    g = tl.arange(0, 16)
    scores = tl.load(Scores + b * 16 + g)
    best = tl.max(scores, 0)
    group = tl.min(tl.where(scores == best, g, 2147483647), 0)
    action = tl.load(Actions + b * 16 + group)
    tl.store(Out + b, group * 144 + action)


def legal_mask(orders: np.ndarray, opaque: np.ndarray) -> np.ndarray:
    ordered = np.take_along_axis(np.broadcast_to(opaque, orders.shape), orders, -1)
    covered = np.bitwise_or.accumulate(ordered, axis=-1)
    previous = np.concatenate((np.zeros_like(covered[..., :1]), covered[..., :-1]), -1)
    exposed = (ordered & ~previous) != 0
    return np.take_along_axis(exposed, np.argsort(orders, axis=-1), -1)


def indices_for(orders: np.ndarray, codes: np.ndarray, targets: np.ndarray) -> np.ndarray:
    colors = np.take_along_axis(np.broadcast_to(codes, orders.shape), orders, -1)
    sentinel = np.full_like(colors[..., :1], 24)
    left = np.concatenate((sentinel, colors), -1)
    right = np.concatenate((colors, sentinel), -1)
    edges = (targets[..., None] * 25 + left) * 25 + right
    return np.concatenate((edges, 10000 + targets[..., None]), -1).astype(np.int32)


def fixture(dataset: TeacherDataset, batch: int) -> dict[str, np.ndarray]:
    indices = [(i * 37) % 3968 for i in range(batch)]
    data = [dataset.raw_sample(i) for i in indices]
    plates = data[0][0].numpy()
    positions = np.stack([x[1].numpy() for x in data])
    targets = np.stack([x[2].numpy() for x in data]).reshape(batch, G, 4)
    next_targets = np.stack([dataset.raw_sample(i + 1)[2].numpy() for i in indices]).reshape(
        batch, G, 4
    )
    powers = np.array([1, 2, 4, 8])
    targets = (targets * powers).sum(-1)
    next_targets = (next_targets * powers).sum(-1)
    paper_ids = np.array(
        [[4 * g + k for k in range(4)] + [64 + 8 * g + k for k in range(8)] for g in range(G)]
    )
    opaque = np.empty((G, 12), np.int32)
    codes = np.empty_like(opaque)
    for g in range(G):
        for k in range(12):
            p = plates[paper_ids[g, k], 4 * g : 4 * g + 4]
            mask = int(((p != 0) * powers).sum())
            black = int(((p == 2) * powers).sum())
            opaque[g, k] = mask
            codes[g, k] = (
                black if mask == 15 else 16 + 2 * (mask.bit_length() - 1) + int(black != 0)
            )
    orders = np.argsort(positions[:, paper_ids], axis=-1)
    after = orders.copy()
    groups = np.empty(batch, np.int32)
    delta_ids = np.zeros((batch, 6), np.int32)
    delta_signs = np.zeros_like(delta_ids)
    labels = np.empty(batch, np.int64)
    for b, sample in enumerate(data):
        action = int(sample[4].item())
        k, depth = divmod(action, 192)
        g = k // 4 if k < 64 else (k - 64) // 8
        local = k % 4 if k < 64 else 4 + (k - 64) % 8
        remaining = orders[b, g][orders[b, g] != local]
        others = paper_ids[g, remaining]
        ranks = positions[b, others] - (positions[b, others] > positions[b, k])
        d = int((ranks < depth).sum())
        after[b, g] = np.insert(remaining, d, local)
        groups[b] = g
        labels[b] = local * 12 + d
    old_ids = indices_for(orders, codes, targets)
    same_target_after = indices_for(after, codes, targets)
    for b, g in enumerate(groups):
        before = set(old_ids[b, g, :13].tolist())
        new = set(same_target_after[b, g, :13].tolist())
        edits = [(x, -1) for x in sorted(before - new)] + [(x, 1) for x in sorted(new - before)]
        assert len(edits) <= 6
        for j, (index, sign) in enumerate(edits):
            delta_ids[b, j], delta_signs[b, j] = index, sign
    refresh = targets != next_targets
    dirty = refresh.copy()
    dirty[np.arange(batch), groups] = True
    return {
        "old_ids": old_ids,
        "new_ids": indices_for(after, codes, next_targets),
        "delta_ids": delta_ids,
        "delta_signs": delta_signs,
        "groups": groups,
        "refresh": refresh,
        "dirty": dirty,
        "old_legal": legal_mask(orders, opaque),
        "new_legal": legal_mask(after, opaque),
        "labels": labels,
    }


class Trainer(nn.Module):
    def __init__(self, weights: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, custom: bool):
        super().__init__()
        self.weight = nn.Parameter(weights.float() / 512)
        self.w1 = nn.Parameter(w1)
        self.w2 = nn.Parameter(w2)
        self.custom = custom

    def forward(self, ids: torch.Tensor):
        x = (
            SparseSum.apply(self.weight, ids)
            if self.custom
            else F.embedding(ids.long(), self.weight).sum(1)
        )
        return F.linear(F.relu(F.linear(x.clamp(0, 1), self.w1)), self.w2)


def benchmark(fn, iterations: int = 100, warmup: int = 10) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(iterations):
            fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) / iterations)
    return {"milliseconds": float(np.median(samples)) * 1000}


def cuda_graph(fn):
    # Every training call, warmup and capture uses the same non-default stream;
    # leaf AccumulateGrad nodes must not be kept alive across different streams.
    for _ in range(5):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = fn()
    return graph, output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 150, 512, 1024, 4096])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-local", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch._dynamo.config.recompile_limit = 64
    torch.manual_seed(7)
    device = torch.device("cuda")
    weights = torch.randint(-127, 128, (E, H), dtype=torch.int16, device=device)
    w1 = torch.empty((M, H), device=device).uniform_(-0.1, 0.1)
    w2 = torch.empty((A, M), device=device).uniform_(-0.1, 0.1)
    float_weights = weights.float() / 512
    records = []
    dataset = TeacherDataset(Path("contests/ahc-074/artifacts/teacher_smoke.bin"))

    def record(name, batch, measurement, **details):
        row = {"name": name, "batch": batch, **measurement, **details}
        row["examples_per_second" if name.startswith("train_") else "inferences_per_second"] = (
            batch / (row["milliseconds"] / 1000)
        )
        records.append(row)
        print(json.dumps(row), flush=True)
        (args.output_dir / "gpu.json").write_text(
            json.dumps(
                {
                    "gpu": torch.cuda.get_device_name(),
                    "torch": torch.__version__,
                    "triton": triton.__version__,
                    "parameters": E * H + M * H + A * M,
                    "results": records,
                },
                indent=2,
            )
        )

    def run_batch(batch: int):
        cpu = fixture(dataset, batch)
        tensors = {
            name: torch.as_tensor(value, device=device).contiguous() for name, value in cpu.items()
        }
        old_ids = tensors["old_ids"].reshape(-1, 14)
        new_ids = tensors["new_ids"].reshape(-1, 14)
        old_acc = torch.empty((batch * G, H), device=device, dtype=torch.int32)
        new_acc = torch.empty_like(old_acc)
        feature_sum[(batch * G,)](weights, old_ids, old_acc, 14, H, H, True)
        feature_sum[(batch * G,)](weights, new_ids, new_acc, 14, H, H, True)

        def scores_from_acc(acc, legal):
            x = (acc.float() / 512).clamp(0, 1)
            scores = F.linear(F.relu(F.linear(x, w1)), w2).reshape(batch, G, 12, 12)
            return scores.masked_fill(~legal[..., None], -torch.inf).flatten(2)

        old_scores_full = scores_from_acc(old_acc, tensors["old_legal"])
        old_scores, old_actions = old_scores_full.max(-1)
        old_scores, old_actions = old_scores.flatten(), old_actions.flatten().to(torch.int32)
        reference_scores = scores_from_acc(new_acc, tensors["new_legal"])
        reference = reference_scores.flatten(1).argmax(-1).to(torch.int32)
        scores_out = torch.empty_like(old_scores)
        actions_out = torch.empty_like(old_actions)
        acc_out = torch.empty_like(old_acc)
        out = torch.empty(batch, dtype=torch.int32, device=device)
        meta = np.zeros((batch, 18), np.int32)
        meta[:, :6] = cpu["delta_ids"]
        meta[:, 6:12] = cpu["delta_signs"]
        meta[:, 12] = cpu["groups"]
        meta[:, 13] = (
            cpu["new_legal"][np.arange(batch), cpu["groups"]] * (1 << np.arange(12))
        ).sum(1)
        meta[:, 14] = (cpu["dirty"] * (1 << np.arange(G))).sum(1)
        meta[:, 15] = (cpu["refresh"] * (1 << np.arange(G))).sum(1)
        refresh_count = cpu["refresh"].sum(1)
        meta[:, 16] = np.cumsum(refresh_count) - refresh_count
        packet_cpu = np.concatenate((meta.ravel(), cpu["new_ids"][cpu["refresh"]].ravel()))
        packet_host = torch.from_numpy(packet_cpu).pin_memory()
        packet = torch.empty(batch * (18 + 16 * 14), dtype=torch.int32, device=device)
        packet[: len(packet_cpu)].copy_(packet_host)

        def fused_call(packed=False):
            fused_dirty[(batch * G,)](
                weights,
                w1,
                w2,
                old_acc,
                new_ids,
                tensors["delta_ids"],
                tensors["delta_signs"],
                tensors["dirty"],
                tensors["refresh"],
                tensors["old_legal"] if packed else tensors["new_legal"],
                old_scores,
                old_actions,
                acc_out,
                scores_out,
                actions_out,
                H,
                M,
                packet,
                batch,
                packed,
            )
            choose_groups[(batch,)](scores_out, actions_out, out)
            return out

        fused_call()
        torch.cuda.synchronize()
        dirty = tensors["dirty"].flatten()
        torch.testing.assert_close(acc_out[dirty], new_acc[dirty], rtol=0, atol=0)
        torch.testing.assert_close(
            scores_out.reshape(batch, G), reference_scores.amax(-1), rtol=2e-5, atol=2e-5
        )
        assert torch.equal(out, reference), int((out != reference).sum())
        graph, graph_out = cuda_graph(fused_call)
        graph.replay()
        assert torch.equal(graph_out, reference)
        record(
            "fused_dirty_cuda_graph",
            batch,
            benchmark(graph.replay, args.iterations),
            dirty_groups_per_case=float(dirty.float().sum().item() / batch),
            action_mismatches=0,
        )

        host_names = ("new_ids", "delta_ids", "delta_signs", "dirty", "refresh", "new_legal")
        host_tensors = {name: torch.from_numpy(cpu[name]).pin_memory() for name in host_names}

        def pipeline_call():
            for name in host_names:
                tensors[name].copy_(host_tensors[name], non_blocking=True)
            graph.replay()
            return graph_out.cpu()

        record(
            "fused_dirty_host_pipeline",
            batch,
            benchmark(pipeline_call, args.iterations),
            input_bytes=sum(t.numel() * t.element_size() for t in host_tensors.values()),
        )

        packed_graph, packed_out = cuda_graph(lambda: fused_call(True))
        packed_graph.replay()
        torch.testing.assert_close(acc_out[dirty], new_acc[dirty], rtol=0, atol=0)
        assert torch.equal(packed_out, reference)
        record("fused_packed_cuda_graph", batch, benchmark(packed_graph.replay, args.iterations))

        def packed_pipeline_call():
            packet[: len(packet_cpu)].copy_(packet_host, non_blocking=True)
            packed_graph.replay()
            return packed_out.cpu()

        record(
            "fused_packed_host_pipeline",
            batch,
            benchmark(packed_pipeline_call, args.iterations),
            input_bytes=packet_host.numel() * packet_host.element_size(),
        )

        def full_call():
            feature_sum[(batch * G,)](weights, new_ids, acc_out, 14, H, H, True)
            return scores_from_acc(acc_out, tensors["new_legal"]).flatten(1).argmax(-1)

        full_graph, full_out = cuda_graph(full_call)
        full_graph.replay()
        assert torch.equal(full_out, reference.long())
        record("nnue_all_groups_cuda_graph", batch, benchmark(full_graph.replay, args.iterations))

        if args.skip_local:
            return

        # Random-access full forward: custom sparse gather + dense heads,
        # the same computation used for independent supervised minibatches.
        rows = tensors["groups"].long()
        local_ids = tensors["old_ids"][torch.arange(batch, device=device), rows].contiguous()
        labels = tensors["labels"]
        local_legal = tensors["old_legal"][torch.arange(batch, device=device), rows].contiguous()
        for custom in (False, True):
            trainer = Trainer(weights, w1.clone(), w2.clone(), custom)
            with torch.no_grad():
                fn = torch.compile(
                    trainer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
                )
                logits = fn(local_ids)
                eager_reference = F.linear(
                    F.relu(
                        F.linear(
                            F.embedding(local_ids.long(), float_weights).sum(1).clamp(0, 1), w1
                        )
                    ),
                    w2,
                )
                torch.testing.assert_close(logits, eager_reference, rtol=1e-4, atol=1e-5)
                graph_local, _ = cuda_graph(lambda fn=fn: fn(local_ids))
                record(
                    "local_full_custom" if custom else "local_full_compiled_embedding",
                    batch,
                    benchmark(graph_local.replay, args.iterations),
                )
            if not args.skip_training and batch >= 512:
                train_fn = torch.compile(trainer, fullgraph=True, dynamic=False)

                def train_step(trainer=trainer, train_fn=train_fn):
                    trainer.zero_grad(set_to_none=True)
                    logits = train_fn(local_ids).reshape(batch, 12, 12)
                    logits = logits.masked_fill(~local_legal[..., None], -torch.inf).flatten(1)
                    loss = F.cross_entropy(logits, labels)
                    loss.backward()
                    return loss

                loss = train_step()
                assert torch.isfinite(loss)
                del loss
                record(
                    "train_forward_backward_custom"
                    if custom
                    else "train_forward_backward_embedding",
                    batch,
                    benchmark(train_step, max(10, args.iterations // 4), 3),
                )
                train_graph, graph_loss = cuda_graph(train_step)
                record(
                    "train_forward_backward_cuda_graph_custom"
                    if custom
                    else "train_forward_backward_cuda_graph_embedding",
                    batch,
                    benchmark(train_graph.replay, args.iterations),
                )
                assert torch.isfinite(graph_loss)
                if custom:
                    reference_trainer = Trainer(weights, w1.clone(), w2.clone(), False)
                    ref_logits = reference_trainer(local_ids).reshape(batch, 12, 12)
                    ref_logits = ref_logits.masked_fill(
                        ~local_legal[..., None], -torch.inf
                    ).flatten(1)
                    F.cross_entropy(ref_logits, labels).backward()
                    torch.testing.assert_close(
                        trainer.weight.grad, reference_trainer.weight.grad, rtol=2e-3, atol=2e-6
                    )
                optimizer = torch.optim.AdamW(
                    trainer.parameters(), lr=0.0005, weight_decay=0.0, fused=True, capturable=True
                )

                def optimization_step(optimizer=optimizer, train_step=train_step):
                    loss = train_step()
                    optimizer.step()
                    return loss

                record(
                    "train_adamw_custom" if custom else "train_adamw_embedding",
                    batch,
                    benchmark(optimization_step, max(10, args.iterations // 4), 3),
                )
                optimizer_graph, optimized_loss = cuda_graph(optimization_step)
                record(
                    "train_adamw_cuda_graph_custom"
                    if custom
                    else "train_adamw_cuda_graph_embedding",
                    batch,
                    benchmark(optimizer_graph.replay, args.iterations),
                )
                assert torch.isfinite(optimized_loss)
        del tensors, old_acc, new_acc, acc_out, graph, full_graph
        torch.cuda.empty_cache()

    for batch in args.batches:
        run_batch(batch)
    dataset.close()


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
