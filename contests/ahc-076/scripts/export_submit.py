"""Export AHC076 policy as a self-contained Q4/FP32 LibTorch C++ submission."""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from ahcrl.contests.ahc076.encoder import MASK_KEY, OBS_KEYS, example_inputs
from ahcrl.contests.ahc076.model import build_model
from ahcrl.envs import RustVecEnv, cargo_server_command
from ahcrl.export import (
    ATCODER_SOURCE_LIMIT_BYTES,
    check_score_parity,
    export_q4_torchscript,
    export_torchscript,
    find_latest_checkpoint,
    load_policy_from_checkpoint,
    render_submission,
    run_preflight,
)

ROOT = Path(__file__).resolve().parents[3]
CONTEST_DIR = ROOT / "contests" / "ahc-076"
ARTIFACT_DIR = CONTEST_DIR / "artifacts" / "ppo"
DEFAULT_OUTPUT = CONTEST_DIR / "eval" / "main.cpp"
DEFAULT_BINARY = CONTEST_DIR / "eval" / "a.out"
RL_TOOLS_MANIFEST = CONTEST_DIR / "rl-tools" / "Cargo.toml"
BUILD_SCRIPT = ROOT / "scripts" / "build_cpp.sh"

CPP_TEMPLATE = r"""// Generated AHC076 LibTorch C++ submission.
#include <ATen/Parallel.h>
#include <torch/csrc/jit/passes/freeze_module.h>
#include <torch/script.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

@AHCRL_RUNTIME@

namespace {
constexpr int BOARD_CHANNELS = 4;
constexpr int BOARD_HEIGHT = 16;
constexpr int BOARD_WIDTH = 16;
constexpr int GLOBAL_DIM = 4;
constexpr int ACTION_COUNT = BOARD_HEIGHT * BOARD_WIDTH;
constexpr int MAX_TURNS = @MAX_TURNS@;
constexpr int MAX_TRIALS = @MAX_TRIALS@;
constexpr bool GREEDY_FIRST = true;
constexpr double TEMPERATURE = @TEMPERATURE@;
constexpr double TIME_BUDGET_SEC = @TIME_BUDGET_SEC@;
constexpr uint32_t SEED = @SEED@u;

const std::string MODEL_DATA =
@MODEL_DATA@
;

struct State {
    std::vector<float> board = std::vector<float>(BOARD_CHANNELS * BOARD_HEIGHT * BOARD_WIDTH, 0.0f);
    std::vector<float> global_feat = std::vector<float>(GLOBAL_DIM, 0.0f);
    std::vector<uint8_t> mask = std::vector<uint8_t>(ACTION_COUNT, 1);

    void encode() {
        // TODO: Fill board, global_feat, and mask identically to rl-tools/src/lib.rs.
    }

    torch::Tensor forward(torch::jit::Module& model) {
        auto b = ahcrl_rt::as_tensor(board, {1, BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH}, torch::kFloat32);
        if constexpr (GLOBAL_DIM > 0) {
            auto g = ahcrl_rt::as_tensor(global_feat, {1, GLOBAL_DIM}, torch::kFloat32);
            return model.forward({b, g}).toTensor();
        }
        return model.forward({b}).toTensor();
    }

    bool read_input() {
        // TODO: Read problem input from std::cin.
        return false;
    }
    bool done() const {
        // TODO: Return true when episode is finished.
        return true;
    }
    void apply(int action) {
        // TODO: Update state and record action identically to rl-tools/src/lib.rs.
        (void)action;
    }
    long long score() const {
        // TODO: Compute exact contest score (used for Best-of-N selection).
        return 0;
    }
    bool is_better_than(const State& other) const {
        return score() > other.score();  // Flip to < for minimization problems.
    }
    void print_output() const {
        // TODO: Print recorded actions to stdout.
    }
};

}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    at::set_num_threads(1);
    at::set_num_interop_threads(1);
    torch::NoGradGuard guard;

    ahcrl_rt::Timer timer;
    auto model = ahcrl_rt::load_model(MODEL_DATA);
    std::mt19937 rng(SEED);
    State initial;
    if (!initial.read_input()) return 0;

    State best = initial;
    bool has_best = false;
    for (int trial = 0; trial < MAX_TRIALS; ++trial) {
        if (trial > 0 && timer.elapsed_sec() >= TIME_BUDGET_SEC) break;
        State state = initial;
        double temp = (trial == 0 && GREEDY_FIRST) ? 0.0 : TEMPERATURE;
        for (int turn = 0; turn < MAX_TURNS && !state.done(); ++turn) {
            state.encode();
            auto logits = state.forward(model);
            int action = ahcrl_rt::select_action(logits, state.mask.data(), ACTION_COUNT, temp, rng);
            if (action < 0) break;
            state.apply(action);
        }
        if (!has_best || state.is_better_than(best)) {
            best = std::move(state);
            has_best = true;
        }
        if (TEMPERATURE <= 0.0) break;
    }
    best.print_output();
    return 0;
}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--latest", action="store_true", help="prefer checkpoint_latest.pt over best"
    )
    parser.add_argument("--fp32", action="store_true", help="embed FP32 TorchScript instead of Q4")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--max-trials", type=int, default=1)
    parser.add_argument("--time-budget", type=float, default=1.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--preflight", action="store_true", help="check size & CPU speed before training"
    )
    parser.add_argument(
        "--compile", action="store_true", help="compile output C++ via scripts/build_cpp.sh"
    )
    parser.add_argument(
        "--check-parity", action="store_true", help="compare RustVecEnv vs C++ on seeds 0..2"
    )
    args = parser.parse_args()

    if args.preflight and args.checkpoint is None:
        policy = build_model({}).policy.eval()
        report = run_preflight(policy, example_inputs(), expected_turns=args.max_turns)
        print(report.format_summary(expected_turns=args.max_turns))
        return

    checkpoint = args.checkpoint or find_latest_checkpoint(
        ARTIFACT_DIR, prefer_best=not args.latest
    )
    policy, _config = load_policy_from_checkpoint(checkpoint, build_model)
    inputs = example_inputs()
    if args.preflight:
        report = run_preflight(policy, inputs, expected_turns=args.max_turns)
        print(report.format_summary(expected_turns=args.max_turns))

    model_bytes = (
        export_torchscript(policy, inputs) if args.fp32 else export_q4_torchscript(policy, inputs)
    )
    source = render_submission(
        CPP_TEMPLATE,
        model_bytes,
        {
            "MAX_TURNS": str(args.max_turns),
            "MAX_TRIALS": str(args.max_trials),
            "TEMPERATURE": repr(args.temperature),
            "TIME_BUDGET_SEC": repr(args.time_budget),
            "SEED": str(args.seed),
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(source, encoding="utf-8")
    cpp_bytes = len(source.encode("utf-8"))
    pct = 100.0 * cpp_bytes / ATCODER_SOURCE_LIMIT_BYTES
    print(f"checkpoint={checkpoint}")
    print(f"model_bytes={len(model_bytes):,} cpp_bytes={cpp_bytes:,} ({pct:.1f}% of 512KiB)")
    print(f"output={args.output}")

    if args.compile or args.check_parity:
        subprocess.run([str(BUILD_SCRIPT), str(args.output), str(DEFAULT_BINARY)], check=True)
        print(f"compiled={DEFAULT_BINARY}")

    if args.check_parity:

        def make_env(num_envs: int, seed_start: int, seed_stride: int) -> RustVecEnv:
            return RustVecEnv(
                cargo_server_command(RL_TOOLS_MANIFEST),
                num_envs,
                seed_start=seed_start,
                seed_stride=seed_stride,
                cwd=ROOT,
            )

        parity = check_score_parity(
            policy=policy,
            make_env=make_env,
            obs_keys=OBS_KEYS,
            mask_key=MASK_KEY,
            cpp_binary=DEFAULT_BINARY,
            tools_dir=CONTEST_DIR / "tools",
            interactive=False,
        )
        print(parity.format_report())
        if not parity.all_match:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
