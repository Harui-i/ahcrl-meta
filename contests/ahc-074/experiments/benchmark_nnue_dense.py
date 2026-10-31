"""Compare sparse gather with dense GEMM for exactly the same NNUE weights.

Dense one-hot inputs are prebuilt outside the timed interval, giving GEMM its
best case. FT uses FP16 tensor cores; clipped activations are checked against
sparse FP32/quantized reference. Head weights and arithmetic stay FP32.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from benchmark_nnue_gpu import A, E, H, M, Trainer, benchmark, cuda_graph, fixture
from torch import nn

from ahcrl.contests.ahc074.teacher_data import TeacherDataset


class Dense(nn.Module):
    embedding: torch.Tensor
    w1: torch.Tensor
    w2: torch.Tensor

    def __init__(self, embedding, w1, w2):
        super().__init__()
        self.register_buffer("embedding", embedding)
        self.register_buffer("w1", w1)
        self.register_buffer("w2", w2)

    def forward(self, one_hot):
        x = (one_hot @ self.embedding).float().clamp(0, 1)
        return F.linear(F.relu(F.linear(x, self.w1)), self.w2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[512, 1024, 4096, 8192])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch._dynamo.config.recompile_limit = 64
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.manual_seed(7)
    weights = torch.randint(-127, 128, (E, H), dtype=torch.int16, device="cuda")
    w1 = torch.empty((M, H), device="cuda").uniform_(-0.1, 0.1)
    w2 = torch.empty((A, M), device="cuda").uniform_(-0.1, 0.1)
    dataset = TeacherDataset(Path("contests/ahc-074/artifacts/teacher_smoke.bin"))
    results = []
    for batch in args.batches:
        data = fixture(dataset, batch)
        ids_all = torch.tensor(data["old_ids"], device="cuda")
        group = torch.tensor(data["groups"], device="cuda").long()
        ids = ids_all[torch.arange(batch, device="cuda"), group].contiguous()
        reference = F.linear(
            F.relu(F.linear(F.embedding(ids.long(), weights.float() / 512).sum(1).clamp(0, 1), w1)),
            w2,
        )
        one_hot = torch.zeros((batch, E), device="cuda", dtype=torch.float16)
        one_hot.scatter_add_(1, ids.long(), torch.ones_like(ids, dtype=torch.float16))
        models = [
            ("sparse_custom", Trainer(weights, w1, w2, True), ids),
            ("dense_fp16_gemm", Dense(weights.half() / 512, w1, w2), one_hot),
            ("dense_fp32_gemm", Dense(weights.float() / 512, w1, w2), one_hot.float()),
        ]
        for name, model, input_ in models:
            compiled = torch.compile(
                model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
            )
            output = compiled(input_)
            torch.testing.assert_close(output, reference, rtol=2e-4, atol=2e-5)
            graph, _ = cuda_graph(lambda compiled=compiled, input_=input_: compiled(input_))
            measurement = benchmark(graph.replay, 80)
            record = {
                "name": name,
                "batch": batch,
                **measurement,
                "group_rows_per_second": batch * 1000 / measurement["milliseconds"],
            }
            results.append(record)
            print(json.dumps(record), flush=True)
            (args.output_dir / "dense_comparison.json").write_text(json.dumps(results, indent=2))
    dataset.close()


if __name__ == "__main__":
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        main()
