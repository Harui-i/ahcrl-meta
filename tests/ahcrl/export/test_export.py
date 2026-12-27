"""Tests for shared Q4/FP32 TorchScript export, preflight, and C++ LibTorch runtime."""

from __future__ import annotations

import copy
import subprocess
from pathlib import Path

import pytest
import torch

from ahcrl.export import (
    base91_encode,
    dequantize_q4_tensor,
    export_q4_torchscript,
    export_torchscript,
    pack_q4_tensor,
    render_submission,
    run_preflight,
)
from ahcrl.nn import GridActorCritic, SetTransformerActorCritic

ROOT = Path(__file__).resolve().parents[3]
BUILD_SCRIPT = ROOT / "scripts" / "build_cpp.sh"

CPP_HARNESS = r"""#include <ATen/Parallel.h>
#include <torch/csrc/jit/passes/freeze_module.h>
#include <torch/script.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

@AHCRL_RUNTIME@

const std::string MODEL_DATA =
@MODEL_DATA@
;

int main() {
    at::set_num_threads(1);
    torch::NoGradGuard guard;
    auto model = ahcrl_rt::load_model(MODEL_DATA);
    std::vector<float> board(1 * 2 * 4 * 4, 0.5f);
    std::vector<float> global_feat(1 * 3, -0.25f);
    auto b = ahcrl_rt::as_tensor(board, {1, 2, 4, 4}, torch::kFloat32);
    auto g = ahcrl_rt::as_tensor(global_feat, {1, 3}, torch::kFloat32);
    auto logits = model.forward({b, g}).toTensor().contiguous();
    const float* ptr = logits.data_ptr<float>();
    std::cout << std::setprecision(7);
    for (int64_t i = 0; i < logits.numel(); ++i) {
        if (i) std::cout << ' ';
        std::cout << ptr[i];
    }
    std::cout << '\n';
    return 0;
}
"""


def test_pack_and_dequantize_q4_modes() -> None:
    small = torch.randn(16, 4)
    packed_small = pack_q4_tensor(small)
    assert packed_small[0] == 1  # FP16 mode
    restored_small = dequantize_q4_tensor(packed_small, tuple(small.shape))
    assert torch.allclose(restored_small, small.to(torch.float16).float())

    large = torch.randn(64, 64)
    packed_large = pack_q4_tensor(large)
    assert packed_large[0] == 0  # Q4 mode
    restored_large = dequantize_q4_tensor(packed_large, tuple(large.shape))
    max_err = float((restored_large - large).abs().max().item())
    assert max_err < 0.35 * float(large.abs().max().item())

    packed_g64 = pack_q4_tensor(large, group_size=64)
    restored_g64 = dequantize_q4_tensor(packed_g64, tuple(large.shape))
    assert torch.equal(
        restored_g64, dequantize_q4_tensor(packed_g64, tuple(large.shape), group_size=64)
    )
    with pytest.raises(ValueError, match="group_size mismatch"):
        dequantize_q4_tensor(packed_g64, tuple(large.shape), group_size=128)
    with pytest.raises(ValueError, match="even integer"):
        pack_q4_tensor(large, group_size=63)


def test_preflight_reports_size_and_latency() -> None:
    model = SetTransformerActorCritic(
        token_dim=6, channels=32, blocks=2, num_heads=4, per_token_actions=1, global_actions=1
    )
    inputs = (torch.randn(1, 8, 6),)
    report = run_preflight(model.policy, inputs, expected_turns=50, warmup_iters=1, bench_iters=3)
    assert report.policy_params > 0
    assert report.q4_bytes < report.fp32_bytes
    assert report.fits_atcoder_512k
    assert report.cpu_ms_per_step > 0.0
    summary = report.format_summary(expected_turns=50)
    assert "preflight:" in summary


def test_cpp_libtorch_loads_q4_and_matches_python_logits(tmp_path: Path) -> None:
    torch.manual_seed(42)
    model = GridActorCritic(
        board_channels=2,
        height=4,
        width=4,
        channels=32,
        blocks=2,
        per_cell_actions=1,
        global_actions=1,
        global_dim=3,
    )
    board = torch.full((1, 2, 4, 4), 0.5, dtype=torch.float32)
    global_feat = torch.full((1, 3), -0.25, dtype=torch.float32)

    # Reference logits using Python-side Q4 dequantization
    q4_policy = copy.deepcopy(model.policy).eval()
    with torch.no_grad():
        for param in q4_policy.parameters():
            param.copy_(dequantize_q4_tensor(pack_q4_tensor(param), tuple(param.shape)))
        expected = q4_policy(board, global_feat).reshape(-1)

    q4_bytes = export_q4_torchscript(model.policy, (board, global_feat))
    source = render_submission(CPP_HARNESS, q4_bytes)
    cpp_path = tmp_path / "test_q4.cpp"
    bin_path = tmp_path / "test_q4.out"
    cpp_path.write_text(source, encoding="utf-8")

    subprocess.run([str(BUILD_SCRIPT), str(cpp_path), str(bin_path)], check=True)
    completed = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
    actual = torch.tensor([float(x) for x in completed.stdout.strip().split()], dtype=torch.float32)

    assert actual.shape == expected.shape
    max_diff = float((actual - expected).abs().max().item())
    assert max_diff < 1e-4, f"C++ Q4 logits diverged from Python Q4 reference: max_diff={max_diff}"

    # Also verify plain FP32 TorchScript loads cleanly with the exact same C++ runtime!
    fp32_bytes = export_torchscript(model.policy, (board, global_feat))
    fp32_cpp = tmp_path / "test_fp32.cpp"
    fp32_bin = tmp_path / "test_fp32.out"
    fp32_cpp.write_text(render_submission(CPP_HARNESS, fp32_bytes), encoding="utf-8")
    subprocess.run([str(BUILD_SCRIPT), str(fp32_cpp), str(fp32_bin)], check=True)
    completed_fp32 = subprocess.run([str(fp32_bin)], check=True, capture_output=True, text=True)
    actual_fp32 = torch.tensor(
        [float(x) for x in completed_fp32.stdout.strip().split()], dtype=torch.float32
    )
    with torch.no_grad():
        expected_fp32 = model.policy.eval()(board, global_feat).reshape(-1)
    assert float((actual_fp32 - expected_fp32).abs().max().item()) < 1e-4
    assert len(base91_encode(q4_bytes)) < len(base91_encode(fp32_bytes))

    # Also verify non-default group_size works end-to-end in C++ Q4Reader!
    q4_g64_policy = copy.deepcopy(model.policy).eval()
    with torch.no_grad():
        for param in q4_g64_policy.parameters():
            param.copy_(
                dequantize_q4_tensor(pack_q4_tensor(param, group_size=64), tuple(param.shape))
            )
        expected_g64 = q4_g64_policy(board, global_feat).reshape(-1)
    q4_g64_bytes = export_q4_torchscript(model.policy, (board, global_feat), group_size=64)
    g64_cpp = tmp_path / "test_q4_g64.cpp"
    g64_bin = tmp_path / "test_q4_g64.out"
    g64_cpp.write_text(render_submission(CPP_HARNESS, q4_g64_bytes), encoding="utf-8")
    subprocess.run([str(BUILD_SCRIPT), str(g64_cpp), str(g64_bin)], check=True)
    completed_g64 = subprocess.run([str(g64_bin)], check=True, capture_output=True, text=True)
    actual_g64 = torch.tensor(
        [float(x) for x in completed_g64.stdout.strip().split()], dtype=torch.float32
    )
    assert float((actual_g64 - expected_g64).abs().max().item()) < 1e-4
