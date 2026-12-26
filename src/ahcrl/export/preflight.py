"""Pre-training preflight checks for submission size, Q4 accuracy, and CPU latency."""

from __future__ import annotations

import copy
import io
import time
from dataclasses import dataclass

import torch
from torch import nn

from ahcrl.export.torchscript import (
    ATCODER_SOURCE_LIMIT_BYTES,
    base91_encode,
    c_string_chunks,
    dequantize_q4_tensor,
    export_q4_torchscript,
    export_torchscript,
    pack_q4_tensor,
)


@dataclass(frozen=True)
class PreflightReport:
    policy_params: int
    fp32_bytes: int
    q4_bytes: int
    estimated_q4_cpp_bytes: int
    fits_atcoder_512k: bool
    q4_max_logit_diff: float
    q4_argmax_match: bool
    cpu_ms_per_step: float
    estimated_episode_sec: float

    def format_summary(self, *, expected_turns: int) -> str:
        size_kb = self.estimated_q4_cpp_bytes / 1024.0
        limit_kb = ATCODER_SOURCE_LIMIT_BYTES / 1024.0
        size_status = "OK" if self.fits_atcoder_512k else "OVER 512KiB!"
        tl_status = "OK" if self.estimated_episode_sec <= 1.5 else "SLOW (>1.5s)!"
        return (
            f"preflight: params={self.policy_params:,} "
            f"fp32={self.fp32_bytes / 1024:.1f}KiB q4={self.q4_bytes / 1024:.1f}KiB "
            f"est_cpp={size_kb:.1f}/{limit_kb:.0f}KiB ({size_status}) | "
            f"q4_max_diff={self.q4_max_logit_diff:.4f} argmax_match={self.q4_argmax_match} | "
            f"cpu={self.cpu_ms_per_step:.3f}ms/step "
            f"est_{expected_turns}turns={self.estimated_episode_sec:.3f}s ({tl_status})"
        )


def run_preflight(
    policy: nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    *,
    expected_turns: int = 100,
    cpp_overhead_bytes: int = 12 * 1024,
    warmup_iters: int = 3,
    bench_iters: int = 20,
) -> PreflightReport:
    """Verify TorchScript traceability, Q4 size/accuracy, and 1-thread CPU latency."""
    cpu_policy = copy.deepcopy(policy).to(device="cpu", dtype=torch.float32).eval()
    cpu_inputs = tuple(t.detach().to(device="cpu") for t in example_inputs)
    policy_params = sum(p.numel() for p in cpu_policy.parameters())

    fp32_bytes = export_torchscript(cpu_policy, cpu_inputs)
    q4_bytes = export_q4_torchscript(cpu_policy, cpu_inputs)
    encoded_q4 = c_string_chunks(base91_encode(q4_bytes)).encode("utf-8")
    estimated_cpp_bytes = len(encoded_q4) + cpp_overhead_bytes

    # Check Q4 quantization error in Python without compiling C++.
    q4_policy = copy.deepcopy(cpu_policy)
    with torch.no_grad():
        for param in q4_policy.parameters():
            packed = pack_q4_tensor(param)
            param.copy_(dequantize_q4_tensor(packed, tuple(param.shape)))
        ref_out = cpu_policy(*cpu_inputs)
        q4_out = q4_policy(*cpu_inputs)
        if isinstance(ref_out, tuple):
            ref_logits, q4_logits = ref_out[0], q4_out[0]
        else:
            ref_logits, q4_logits = ref_out, q4_out
        q4_max_logit_diff = float((ref_logits - q4_logits).abs().max().item())
        q4_argmax_match = bool(torch.equal(ref_logits.argmax(dim=-1), q4_logits.argmax(dim=-1)))

    # Benchmark frozen TorchScript on single-threaded CPU (matches AtCoder judge).
    prev_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        loaded = torch.jit.load(io.BytesIO(fp32_bytes), map_location="cpu")
        loaded.eval()
        with torch.no_grad():
            for _ in range(warmup_iters):
                loaded(*cpu_inputs)
            started = time.perf_counter()
            for _ in range(bench_iters):
                loaded(*cpu_inputs)
            elapsed = time.perf_counter() - started
    finally:
        torch.set_num_threads(prev_threads)

    ms_per_step = (elapsed / max(bench_iters, 1)) * 1000.0
    estimated_episode_sec = (ms_per_step / 1000.0) * expected_turns
    return PreflightReport(
        policy_params=policy_params,
        fp32_bytes=len(fp32_bytes),
        q4_bytes=len(q4_bytes),
        estimated_q4_cpp_bytes=estimated_cpp_bytes,
        fits_atcoder_512k=estimated_cpp_bytes <= ATCODER_SOURCE_LIMIT_BYTES,
        q4_max_logit_diff=q4_max_logit_diff,
        q4_argmax_match=q4_argmax_match,
        cpu_ms_per_step=ms_per_step,
        estimated_episode_sec=estimated_episode_sec,
    )
