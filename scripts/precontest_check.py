"""Pre-contest verification: generate AtCoder Code Test C++ probes and verify CUDA/BF16/compile."""

# ruff: noqa: E501

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import cast

import torch

from ahcrl.export import (
    dequantize_q4_tensor,
    export_q4_torchscript,
    pack_q4_tensor,
    render_submission,
    run_preflight,
)
from ahcrl.nn import GridActorCritic, MLPActorCritic, SetTransformerActorCritic
from ahcrl.training import FP32MasterWeights, HybridModularOptimizer, build_optimizer

PROBE_CPP_TEMPLATE = r"""#include <ATen/Parallel.h>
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
    at::set_num_interop_threads(1);
    torch::NoGradGuard guard;
    ahcrl_rt::Timer t0;
    auto model = ahcrl_rt::load_model(MODEL_DATA);
    double load_ms = t0.elapsed_sec() * 1000.0;
    @INPUTS@
    for (int i = 0; i < 3; ++i) model.forward(in);
    ahcrl_rt::Timer t1;
    torch::Tensor out;
    for (int i = 0; i < 20; ++i) out = model.forward(in).toTensor();
    double step_ms = t1.elapsed_sec() * 1000.0 / 20.0;
    out = out.contiguous();
    const float* p = out.data_ptr<float>();
    std::cout << std::fixed << std::setprecision(5)
              << "load_ms=" << load_ms << " step_ms=" << step_ms << " logits0..4=";
    for (int i = 0; i < std::min<int64_t>(5, out.numel()); ++i) std::cout << p[i] << " ";
    std::cout << "\n";
    return 0;
}
"""


def _build_cases() -> dict[str, tuple[torch.nn.Module, tuple[torch.Tensor, ...], str]]:
    return {
        "grid": (
            GridActorCritic(
                board_channels=4,
                height=16,
                width=16,
                channels=64,
                blocks=4,
                per_cell_actions=1,
                global_actions=1,
                global_dim=4,
                global_context=True,
                grid_attention=True,
            ),
            (torch.full((1, 4, 16, 16), 0.25), torch.full((1, 4), -0.5)),
            "auto a=torch::full({1,4,16,16},0.25f); auto b=torch::full({1,4},-0.5f); std::vector<torch::jit::IValue> in={a,b};",
        ),
        "set": (
            SetTransformerActorCritic(
                token_dim=8,
                channels=64,
                blocks=2,
                num_heads=4,
                per_token_actions=1,
                global_actions=1,
                global_dim=4,
            ),
            (torch.full((1, 16, 8), 0.25), torch.full((1, 4), -0.5)),
            "auto a=torch::full({1,16,8},0.25f); auto b=torch::full({1,4},-0.5f); std::vector<torch::jit::IValue> in={a,b};",
        ),
        "mlp": (
            MLPActorCritic(obs_dim=32, action_dim=16, channels=128, blocks=2),
            (torch.full((1, 32), 0.25),),
            "auto a=torch::full({1,32},0.25f); std::vector<torch::jit::IValue> in={a};",
        ),
    }


def generate_codetest_probes(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (model, inputs, cpp_in) in _build_cases().items():
        torch.manual_seed(0)
        policy = cast(torch.nn.Module, model.policy).eval()
        q4_ref = copy.deepcopy(policy)
        with torch.no_grad():
            for param in q4_ref.parameters():
                param.copy_(dequantize_q4_tensor(pack_q4_tensor(param), tuple(param.shape)))
            ref_logits = q4_ref(*inputs).reshape(-1)[:5].tolist()
        q4_bytes = export_q4_torchscript(policy, inputs)
        source = render_submission(PROBE_CPP_TEMPLATE, q4_bytes, {"INPUTS": cpp_in})
        out_cpp = out_dir / f"codetest_{name}.cpp"
        out_cpp.write_text(source, encoding="utf-8")
        report = run_preflight(policy, inputs, expected_turns=100)
        print(f"=== {name}: {out_cpp} ({len(source.encode()) / 1024:.1f} KiB) ===")
        print(" ", report.format_summary(expected_turns=100))
        print("  expected logits0..4:", " ".join(f"{x:.5f}" for x in ref_logits))


def verify_cuda_compile_bf16() -> None:
    if not torch.cuda.is_available():
        print("CUDA unavailable; skipping GPU compile/BF16 check.")
        return
    device = torch.device("cuda")
    print(f"=== CUDA + BF16 + torch.compile + Modula ({torch.cuda.get_device_name(0)}) ===")
    cases: list[tuple[str, torch.nn.Module, tuple[torch.Tensor, ...]]] = [
        (
            "grid",
            GridActorCritic(
                board_channels=4,
                height=16,
                width=16,
                channels=64,
                blocks=4,
                global_dim=4,
                global_context=True,
                grid_attention=True,
            ),
            (torch.randn(8, 4, 16, 16, device=device), torch.randn(8, 4, device=device)),
        ),
        (
            "set",
            SetTransformerActorCritic(
                token_dim=8, channels=64, blocks=2, num_heads=4, global_dim=4
            ),
            (torch.randn(8, 16, 8, device=device), torch.randn(8, 4, device=device)),
        ),
        (
            "mlp",
            MLPActorCritic(obs_dim=32, action_dim=16, channels=128, blocks=2),
            (torch.randn(8, 32, device=device),),
        ),
    ]
    for name, model, inp in cases:
        model = model.to(device)
        master = FP32MasterWeights(model)
        optimizer = build_optimizer(
            model=model,
            master_weights=master,
            config={
                "optimizer": "modula",
                "lr": 5e-4,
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
        compiled = torch.compile(model)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, value = compiled(*inp)
            loss = logits.float().square().mean() + value.float().square().mean()
        loss.backward()
        master.copy_gradients_from_model()
        grad_norm = optimizer.validate_gradients()
        optimizer.step()
        master.copy_master_to_model()
        print(f"  {name}: OK grad_norm={grad_norm:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/ahc076_codetest"),
        help="directory where AtCoder Code Test C++ probes are written",
    )
    parser.add_argument("--skip-cuda", action="store_true")
    args = parser.parse_args()

    generate_codetest_probes(args.out_dir)
    if not args.skip_cuda:
        verify_cuda_compile_bf16()


if __name__ == "__main__":
    main()
