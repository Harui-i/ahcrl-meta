"""Export an AHC061 ch64blocks4 RoPE checkpoint as a single-file C++ submission."""

from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path

import torch

from ahcrl.contests.ahc061.train_ppo import create_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_pure_cpp_search import _compact_cpp, render_pure_cpp_search  # noqa: E402
from export_torchscript_submit import base91_encode  # noqa: E402

SOURCE_LIMIT = 512 * 1024
SCRIPTS = Path(__file__).resolve().parent


def pack_tensor(name: str, tensor: torch.Tensor) -> bytes:
    data = tensor.detach().float()
    key = name.encode("ascii")
    if data.ndim < 2:
        return (
            bytes([len(key)]) + key + struct.pack("<HH", data.numel(), 0) + data.numpy().tobytes()
        )

    matrix = data.flatten(1)
    scales = (matrix.abs().amax(dim=1, keepdim=True) / 127).clamp_min(2**-24).half()
    codes = (matrix / scales.float()).round().clamp(-127, 127).to(torch.int8)
    rows, cols = matrix.shape
    packed = bytearray(bytes([len(key)]) + key + struct.pack("<HH", rows, cols))
    for scale, row in zip(scales.numpy(), codes.numpy(), strict=True):
        packed += scale.tobytes() + row.tobytes()
    return bytes(packed)


def render(
    weights: bytes,
    gamma: float,
    reward_std: float,
    time_limit_ms: int,
    *,
    reward_std_table: list[float] | None = None,
    pf_particles: int = 64,
    m8_pf_particles: int = 0,
    top_k: int = 5,
    policy_weight: float = 0.15,
    skip_prob: float = 1.0,
    policy_tta: int = 1,
    value_tta: int = 1,
    two_step_k: int = 0,
    two_step_child_k: int = 3,
    two_step_tie_gap: float = 0.25,
    two_step_weight: float = 0.5,
    two_step_child_pw: float = 0.0,
    endgame_turns: int = 0,
    endgame_beam: int = 12,
    endgame_k: int = 5,
    endgame_pw: float = 0.0,
    endgame_step_pw: float = 0.0,
    endgame_value_prune: bool = False,
    two_step_max_m: int = 8,
    late_three_step_turn: int = 100,
    u1_fast_beam_turns: int = 0,
    u1_fast_beam_max_m: int = 2,
    u1_beam_width: int = 32,
    u1_beam_k: int = 6,
    u1_beam_pw: float = 0.0,
) -> str:
    # Reuse the existing AVX2 kernels, game implementation, feature encoder and protocol.
    cpp = render_pure_cpp_search(
        base91_encode(weights),
        checkpoint_name="",
        packed_size=len(weights),
        pf_particles=pf_particles,
        channels=64,
        blocks=4,
        gamma=gamma,
        reward_std=reward_std,
        top_k=top_k,
        num_samples=1,
        policy_weight=policy_weight,
        skip_prob=skip_prob,
        policy_tta=policy_tta,
        value_tta=value_tta,
        two_step_tie_gap=two_step_tie_gap,
        two_step_k=two_step_k,
        two_step_weight=two_step_weight,
        time_limit_ms=time_limit_ms,
    )
    cpp = cpp.replace("#include <vector>", "#include <vector>\n#include <unordered_map>")
    lines = cpp.splitlines(keepends=True)
    unused_constants = (
        "MODEL_VALUE_",
        "MODEL_GROUPS",
        "MODEL_KERNEL_SIZE",
        "MODEL_GLOBAL_CONTEXT",
        "MODEL_GRID_ATTENTION",
        "RESIDUAL_BRANCH_SCALE",
        "SEARCH_NUM_SAMPLES",
        "SEARCH_CHILD_PF",
        "SEARCH_THREE_STEP_",
        "SEARCH_POLICY_TEMP",
        "SEARCH_ADAPTIVE_",
        "SEARCH_LOG_STATS",
        "SEARCH_RESERVE_",
        "SEARCH_MIN_",
    )
    cpp = "".join(
        line
        for line in lines
        if not (line.startswith("constexpr ") and line.split()[2].startswith(unused_constants))
    )

    def replace(start: str, end: str, contents: str = "") -> None:
        nonlocal cpp
        begin_at = cpp.index("\n" + start) + 1
        end_at = cpp.index("\n" + end, begin_at) + 1
        cpp = cpp[:begin_at] + contents + cpp[end_at:]

    replace("struct SearchStats", "const string kBase91Alphabet")
    replace("struct Q4Reader", "inline float exact_gelu")
    replace("inline void linear_fwd", "void layer_norm_inplace")
    replace(
        "void group_norm_relu_nhwc",
        "struct SplitMix64",
        _compact_cpp((SCRIPTS / "rope_submit_model.inc").read_text()),
    )
    eg_val_prune = "true" if endgame_value_prune else "false"
    std_table = [reward_std] * 35 if reward_std_table is None else reward_std_table
    std_table_literal = ", ".join(f"{v:.8g}" for v in std_table)
    extra_constants = (
        f"constexpr double SEARCH_REWARD_STD_TABLE[35] = {{{std_table_literal}}};\n"
        f"constexpr int SEARCH_TWO_STEP_CHILD_K = {two_step_child_k};\n"
        f"constexpr double SEARCH_TWO_STEP_CHILD_PW = {two_step_child_pw};\n"
        f"constexpr int SEARCH_TWO_STEP_MAX_M = {two_step_max_m};\n"
        f"constexpr int SEARCH_LATE_THREE_STEP_TURN = {late_three_step_turn};\n"
        f"constexpr int SEARCH_ENDGAME_TURNS = {endgame_turns};\n"
        f"constexpr int SEARCH_ENDGAME_BEAM = {endgame_beam};\n"
        f"constexpr int SEARCH_ENDGAME_K = {endgame_k};\n"
        f"constexpr double SEARCH_ENDGAME_PW = {endgame_pw};\n"
        f"constexpr double SEARCH_ENDGAME_STEP_PW = {endgame_step_pw};\n"
        f"constexpr bool SEARCH_ENDGAME_VALUE_PRUNE = {eg_val_prune};\n"
        f"constexpr int SEARCH_U1_FAST_BEAM_TURNS = {u1_fast_beam_turns};\n"
        f"constexpr int SEARCH_U1_FAST_BEAM_MAX_M = {u1_fast_beam_max_m};\n"
        f"constexpr int SEARCH_U1_BEAM_WIDTH = {u1_beam_width};\n"
        f"constexpr int SEARCH_U1_BEAM_K = {u1_beam_k};\n"
        f"constexpr double SEARCH_U1_BEAM_PW = {u1_beam_pw};\n"
    )
    if m8_pf_particles > 0:
        cpp = cpp.replace(
            "pfilters.emplace_back(PF_PARTICLES,",
            f"pfilters.emplace_back(st.m == 8 ? {m8_pf_particles} : PF_PARTICLES,",
            1,
        )
    replace("inline pair<int, int> d4_coord", "double official_score_f64", extra_constants)
    replace(
        "pair<int, int> choose_action",
        "int main()",
        _compact_cpp((SCRIPTS / "rope_submit_search.inc").read_text()) + "}\n",
    )
    replace(
        "if constexpr (SEARCH_LOG_STATS)",
        "return 0;",
        """#ifdef AHC061_BENCH_STATS
cerr << "SEARCH_STATS"
     << " policy=" << g_stats.policy
     << " one_ply=" << g_stats.one_ply
     << " value=" << g_stats.value
     << " time_skip=" << g_stats.time_skip
     << " elapsed_ms="
     << chrono::duration<double, milli>(chrono::steady_clock::now() - g_start_time).count()
     << '\\n';
#endif
""",
    )
    return cpp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-limit-ms", type=int, default=1600)
    parser.add_argument("--pf-particles", type=int, default=64)
    parser.add_argument("--m8-pf-particles", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--policy-weight", type=float, default=0.15)
    parser.add_argument("--skip-prob", type=float, default=1.0)
    parser.add_argument("--policy-tta", type=int, default=1, choices=[1, 2, 4, 8])
    parser.add_argument("--value-tta", type=int, default=1, choices=[1, 2, 4, 8])
    parser.add_argument("--two-step-k", type=int, default=0)
    parser.add_argument("--two-step-child-k", type=int, default=3)
    parser.add_argument("--two-step-tie-gap", type=float, default=0.25)
    parser.add_argument("--two-step-weight", type=float, default=0.5)
    parser.add_argument("--two-step-child-pw", type=float, default=0.0)
    parser.add_argument("--endgame-turns", type=int, default=0)
    parser.add_argument("--endgame-beam", type=int, default=12)
    parser.add_argument("--endgame-k", type=int, default=5)
    parser.add_argument("--endgame-pw", type=float, default=0.0)
    parser.add_argument("--endgame-step-pw", type=float, default=0.0)
    parser.add_argument("--endgame-value-prune", action="store_true")
    parser.add_argument("--two-step-max-m", type=int, default=8)
    parser.add_argument("--late-three-step-turn", type=int, default=100)
    parser.add_argument("--u1-fast-beam-turns", type=int, default=0)
    parser.add_argument("--u1-fast-beam-max-m", type=int, default=2)
    parser.add_argument("--u1-beam-width", type=int, default=32)
    parser.add_argument("--u1-beam-k", type=int, default=6)
    parser.add_argument("--u1-beam-pw", type=float, default=0.0)
    args = parser.parse_args()
    if args.two_step_k >= 2 and args.top_k < 2:
        parser.error("--two-step-k >= 2 requires --top-k >= 2")
    if args.m8_pf_particles < 0:
        parser.error("--m8-pf-particles must be >= 0")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = argparse.Namespace(**checkpoint["config"])
    if (config.model_channels, config.model_blocks, config.model_token_heads) != (64, 4, 2):
        parser.error("expected a ch64blocks4 checkpoint with two RoPE attention heads")

    model = create_model(config, torch.device("cpu"))
    model.load_state_dict(checkpoint["model"])
    normalizer = model.observation_normalizer
    if normalizer is None:
        parser.error("expected trained observation normalization")
    stats = checkpoint["extras"]["reward_scaler"]
    if stats.get("per_mu"):
        counts = stats["count"]
        m2s = stats["m2"]
        if len(counts) != 35 or len(m2s) != 35:
            parser.error(f"expected 35 per-MU reward_scaler buckets, got {len(counts)}")
        observed = [
            max(math.sqrt(m2 / cnt), stats["epsilon"])
            for cnt, m2 in zip(counts, m2s, strict=True)
            if cnt > 0
        ]
        fallback = sum(observed) / len(observed) if observed else max(stats["epsilon"], 1.0)
        reward_std_table = [
            max(math.sqrt(m2 / cnt), stats["epsilon"]) if cnt > 0 else fallback
            for cnt, m2 in zip(counts, m2s, strict=True)
        ]
        reward_std = fallback
    else:
        reward_std = max(math.sqrt(stats["m2"] / stats["count"]), stats["epsilon"])
        reward_std_table = [reward_std] * 35
    mean, invstd = normalizer.effective_affine()
    weights = b"".join(
        pack_tensor(name, tensor)
        for name, tensor in (
            *model.named_parameters(),
            ("obs_mean", mean.flatten()),
            ("obs_invstd", invstd.flatten()),
        )
    )

    source = render(
        weights,
        config.gamma,
        reward_std,
        args.time_limit_ms,
        reward_std_table=reward_std_table,
        pf_particles=args.pf_particles,
        m8_pf_particles=args.m8_pf_particles,
        top_k=args.top_k,
        policy_weight=args.policy_weight,
        skip_prob=args.skip_prob,
        policy_tta=args.policy_tta,
        value_tta=args.value_tta,
        two_step_k=args.two_step_k,
        two_step_child_k=args.two_step_child_k,
        two_step_tie_gap=args.two_step_tie_gap,
        two_step_weight=args.two_step_weight,
        two_step_child_pw=args.two_step_child_pw,
        endgame_turns=args.endgame_turns,
        endgame_beam=args.endgame_beam,
        endgame_k=args.endgame_k,
        endgame_pw=args.endgame_pw,
        endgame_step_pw=args.endgame_step_pw,
        endgame_value_prune=args.endgame_value_prune,
        two_step_max_m=args.two_step_max_m,
        late_three_step_turn=args.late_three_step_turn,
        u1_fast_beam_turns=args.u1_fast_beam_turns,
        u1_fast_beam_max_m=args.u1_fast_beam_max_m,
        u1_beam_width=args.u1_beam_width,
        u1_beam_k=args.u1_beam_k,
        u1_beam_pw=args.u1_beam_pw,
    )
    encoded = source.encode("ascii")
    if len(encoded) > SOURCE_LIMIT:
        parser.error(f"source is {len(encoded)} bytes, over the {SOURCE_LIMIT}-byte limit")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(encoded)
    print(f"{args.output}: {len(encoded)} bytes ({len(encoded) / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
