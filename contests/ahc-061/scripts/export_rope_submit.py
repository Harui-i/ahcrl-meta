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


def render(weights: bytes, gamma: float, reward_std: float, time_limit_ms: int) -> str:
    # Reuse the existing AVX2 kernels, game implementation, feature encoder and protocol.
    cpp = render_pure_cpp_search(
        base91_encode(weights),
        checkpoint_name="",
        packed_size=len(weights),
        pf_particles=64,
        channels=64,
        blocks=4,
        gamma=gamma,
        reward_std=reward_std,
        top_k=5,
        num_samples=1,
        policy_weight=0.15,
        skip_prob=1.0,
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
        "SEARCH_SKIP_PROB",
        "SEARCH_TWO_STEP_",
        "SEARCH_THREE_STEP_",
        "SEARCH_POLICY_TTA",
        "SEARCH_VALUE_TTA",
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
    replace("inline pair<int, int> d4_coord", "double official_score_f64")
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
    args = parser.parse_args()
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
    reward_std = max(math.sqrt(stats["m2"] / stats["count"]), stats["epsilon"])
    mean, invstd = normalizer.effective_affine()
    weights = b"".join(
        pack_tensor(name, tensor)
        for name, tensor in (
            *model.named_parameters(),
            ("obs_mean", mean.flatten()),
            ("obs_invstd", invstd.flatten()),
        )
    )

    source = render(weights, config.gamma, reward_std, args.time_limit_ms)
    encoded = source.encode("ascii")
    if len(encoded) > SOURCE_LIMIT:
        parser.error(f"source is {len(encoded)} bytes, over the {SOURCE_LIMIT}-byte limit")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(encoded)
    print(f"{args.output}: {len(encoded)} bytes ({len(encoded) / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
