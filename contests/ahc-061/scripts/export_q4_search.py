"""Export Q4 Policy+Value C++ submission with 1-step Expectimax lookahead for AHC061."""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from export_torchscript_submit import (  # noqa: E402
    _q4_tensor_names,
    base91_encode,
    load_export_model,
    render_q4_cpp,
)

from ahcrl.contests.ahc061.model import PPOModel  # noqa: E402


def _q4_value_tensor_names(model: PPOModel) -> list[str]:
    names = [
        "value.input_adapter.embeddings.0.weight",
        "value.input_adapter.embeddings.1.weight",
        "value.input_adapter.embeddings.2.weight",
        "value.cell_encoder.0.weight",
        "value.cell_encoder.0.bias",
        "value.cell_encoder.2.weight",
        "value.cell_encoder.2.bias",
        "value.trunk.0.weight",
        "value.trunk.1.weight",
        "value.trunk.1.bias",
    ]
    for idx in range(3, len(model.value.trunk)):
        block = model.value.trunk[idx]
        prefix = f"value.trunk.{idx}"
        if hasattr(block, "qkv"):
            names.extend(
                (
                    f"{prefix}.norm.weight",
                    f"{prefix}.norm.bias",
                    f"{prefix}.qkv.weight",
                    f"{prefix}.qkv.bias",
                    f"{prefix}.proj.weight",
                    f"{prefix}.proj.bias",
                    f"{prefix}.layer_scale",
                )
            )
            continue
        names.extend(
            (
                f"{prefix}.layer_scale",
                f"{prefix}.depthwise.weight",
                f"{prefix}.depthwise.bias",
                f"{prefix}.norm.weight",
                f"{prefix}.norm.bias",
                f"{prefix}.pointwise.0.weight",
                f"{prefix}.pointwise.0.bias",
                f"{prefix}.pointwise.2.weight",
                f"{prefix}.pointwise.2.bias",
            )
        )
        if getattr(block, "global_context", False):
            names.extend(
                (
                    f"{prefix}.gc_mlp.0.weight",
                    f"{prefix}.gc_mlp.0.bias",
                    f"{prefix}.gc_mlp.2.weight",
                    f"{prefix}.gc_mlp.2.bias",
                )
            )
    names.extend(
        (
            "value.critic_player_encoder.0.weight",
            "value.critic_player_encoder.0.bias",
            "value.critic_encoder.0.weight",
            "value.critic_encoder.0.bias",
            "value.mlp.0.weight",
            "value.mlp.0.bias",
            "value.mlp.2.weight",
            "value.mlp.2.bias",
            "value.mlp.4.weight",
            "value.mlp.4.output_gain",
        )
    )
    return names


_FP16_MAX_ELEMENTS = 2048

_Q8_HEAD_NAMES = frozenset(
    {
        "policy.policy.query_mlp.0.weight",
        "policy.policy.query_mlp.2.weight",
        "policy.policy.key_mlp.0.weight",
        "policy.policy.key_mlp.2.weight",
        "policy.policy.rel_proj.weight",
        "value.critic_encoder.0.weight",
        "value.mlp.2.weight",
    }
)


def resolve_q8_names(
    all_names: list[str],
    *,
    q8_heads: bool = False,
    q8_attn: bool = False,
    grid_attention: bool = False,
) -> frozenset[str]:
    q8_set: set[str] = set(_Q8_HEAD_NAMES) if q8_heads else set()
    if q8_heads and grid_attention:
        q8_set.discard("policy.policy.query_mlp.0.weight")
    if q8_attn:
        for name in all_names:
            if ".qkv.weight" in name or ".proj.weight" in name:
                q8_set.add(name)
    return frozenset(q8_set)


def _pack_tensors_q4(
    tensors: list[torch.Tensor],
    names: list[str] | None = None,
    q8_names: frozenset[str] = frozenset(),
) -> bytearray:
    packed = bytearray()
    for idx, tensor in enumerate(tensors):
        values = tensor.reshape(-1)
        n = values.numel()
        name = names[idx] if names is not None and idx < len(names) else ""
        if n < _FP16_MAX_ELEMENTS:
            packed += b"\x01" + struct.pack("<I", n)
            packed += values.to(torch.float16).numpy().tobytes()
            continue
        if name in q8_names:
            packed += b"\x02" + struct.pack("<I", n)
            codes = bytearray()
            scales = bytearray()
            for start in range(0, n, 128):
                group = values[start : start + 128]
                scale = float(group.abs().max()) / 127.0
                if scale == 0.0:
                    scale = 1.0
                q = torch.clamp(torch.round(group / scale), -127, 127).to(torch.int8)
                codes += q.numpy().tobytes()
                scales += struct.pack("<f", scale)
            packed += codes + scales
            continue
        packed += b"\x00" + struct.pack("<I", n)
        codes = bytearray()
        scales = bytearray()
        for start in range(0, n, 128):
            group = values[start : start + 128]
            scale = float(group.abs().max()) / 7.0
            if scale == 0.0:
                scale = 1.0
            q = torch.clamp(torch.round(group / scale), -8, 7).to(torch.int8).tolist()
            scales += torch.tensor([scale], dtype=torch.float16).numpy().tobytes()
            for index in range(0, len(q), 2):
                lo = q[index] & 0xF
                hi = (q[index + 1] & 0xF) if index + 1 < len(q) else 0
                codes.append(lo | (hi << 4))
        packed += codes + scales
    return packed


def pack_q4_policy_value(
    checkpoint_path: Path,
    config: dict[str, object],
    *,
    q8_heads: bool = False,
    q8_attn: bool = False,
) -> tuple[bytes, float]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    rs = (checkpoint.get("extras") or {}).get("reward_scaler")
    if isinstance(rs, dict) and rs.get("count", 0) > 0:
        reward_std = max(math.sqrt(float(rs["m2"]) / float(rs["count"])), float(rs["epsilon"]))
    else:
        reward_std = 1.0

    model = load_export_model(checkpoint_path, config)
    state_dict = model.state_dict()
    policy_names = _q4_tensor_names(model)
    value_names = _q4_value_tensor_names(model)
    all_names = policy_names + value_names
    missing = [name for name in all_names if name not in state_dict]
    if missing:
        raise ValueError("q4 policy+value model is missing tensors: " + ", ".join(missing))
    tensors = [state_dict[name].detach().float().contiguous() for name in all_names]
    obs_normalizer = model.observation_normalizer
    if obs_normalizer is None:
        raise ValueError("q4 submit requires observation normalization")
    mean, invstd = obs_normalizer.effective_affine()
    tensors.append(mean.detach().float().contiguous())
    tensors.append(invstd.detach().float().contiguous())
    tensor_names = [*all_names, "obs_norm.mean", "obs_norm.invstd"]

    # Version 5: Policy + Value Q4 bundle
    packed = bytearray(b"AHC061Q4\x05")
    packed += struct.pack("<H", len(policy_names) + len(value_names))
    q8_names = resolve_q8_names(
        all_names,
        q8_heads=q8_heads,
        q8_attn=q8_attn,
        grid_attention=bool(config.get("model_grid_attention", False)),
    )
    packed += _pack_tensors_q4(
        tensors,
        names=tensor_names,
        q8_names=q8_names,
    )
    return bytes(packed), reward_std


def render_q4_search_cpp(
    encoded: str,
    *,
    checkpoint_name: str,
    packed_size: int,
    pf_particles: int,
    channels: int,
    blocks: int,
    critic_channels: int | None = None,
    kernel_size: int = 3,
    global_context: bool = False,
    grid_attention: bool = False,
    gamma: float,
    reward_std: float,
    top_k: int,
    num_samples: int,
    policy_weight: float,
    skip_prob: float,
    time_limit_ms: int,
    direct_final_score: bool = False,
    child_pf_particles: int = 32,
    two_step_tie_gap: float = 0.0,
    two_step_k: int = 3,
    two_step_weight: float = 0.65,
    three_step_tie_gap: float = 0.0,
    policy_tta: int = 1,
    value_tta: int = 1,
    policy_temp: float = 1.0,
    adaptive_mu: bool = False,
    adaptive_mu_mode: str | None = None,
    search_stats: bool = False,
) -> str:
    resolved_mu_mode = (
        adaptive_mu_mode if adaptive_mu_mode is not None else ("both" if adaptive_mu else "off")
    )
    if resolved_mu_mode not in {"off", "both", "m6_only", "u1m4_only"}:
        raise ValueError(f"unsupported adaptive_mu_mode: {resolved_mu_mode!r}")
    mu_enable_m6 = resolved_mu_mode in {"both", "m6_only"}
    mu_enable_u1m4 = resolved_mu_mode in {"both", "u1m4_only"}
    v_channels = (
        channels if critic_channels is None or critic_channels <= 0 else int(critic_channels)
    )
    source = render_q4_cpp(
        encoded,
        checkpoint_name=checkpoint_name,
        packed_size=packed_size,
        pf_particles=pf_particles,
        temperature=0.0,
        channels=channels,
        blocks=blocks,
        kernel_size=kernel_size,
        global_context=global_context,
        grid_attention=grid_attention,
    )
    old_ch_const = f"constexpr int MODEL_CHANNELS = {channels};"
    assert old_ch_const in source
    source = source.replace(
        old_ch_const,
        f"{old_ch_const}\nconstexpr int MODEL_VALUE_CHANNELS = {v_channels};",
        1,
    )
    # 1. Update header version & tensor count in Q4Reader
    source = source.replace(
        'if (data.at(pos++) != 4) throw runtime_error("unsupported q4 model");',
        'if (data.at(pos++) != 5) throw runtime_error("unsupported q4 model");',
    )
    source = source.replace(
        "(has_gc ? (26 + 13 * blocks_count) : (26 + 9 * blocks_count)) + (has_ga ? 7 : 0)",
        "(has_gc ? (46 + 26 * blocks_count) : (46 + 18 * blocks_count)) + (has_ga ? 14 : 0)",
    )
    # 2. Add ValueNetwork fields, loader, and forward_value to Q4Policy
    old_members = """    Tensor readout_weight, readout_gain;
    Tensor mean, invstd;"""
    new_members = """    Tensor readout_weight, readout_gain;
    int v_channels = MODEL_VALUE_CHANNELS;
    int v_groups = 1;
    Tensor v_owner_embedding, v_level_embedding, v_position_embedding;
    Tensor v_cell_encoder1_weight, v_cell_encoder1_bias;
    Tensor v_cell_encoder2_weight, v_cell_encoder2_bias;
    Tensor v_trunk_weight, v_trunk_norm_weight, v_trunk_norm_bias;
    vector<ConvNeXtBlock> v_blocks;
    GridAttentionBlock v_grid_attn;
    Tensor v_cplayer_weight, v_cplayer_bias;
    Tensor v_cenc_weight, v_cenc_bias;
    Tensor v_mlp1_weight, v_mlp1_bias;
    Tensor v_mlp2_weight, v_mlp2_bias;
    Tensor v_readout_weight, v_readout_gain;
    Tensor mean, invstd;"""
    assert old_members in source
    source = source.replace(old_members, new_members, 1)

    old_load_tail = """        readout_weight = reader.take({1, channels});
        readout_gain = reader.take({1});
        mean = reader.take({1, NUM_PLANES, 1, 1});
        invstd = reader.take({1, NUM_PLANES, 1, 1});"""
    new_load_tail = """        readout_weight = reader.take({1, channels});
        readout_gain = reader.take({1});
        v_channels = MODEL_VALUE_CHANNELS;
        v_groups = 1;
        for (int g = min(8, v_channels); g >= 1; --g) {
            if (v_channels % g == 0) { v_groups = g; break; }
        }
        const int v_gc_hidden = max(16, v_channels / 2);
        v_owner_embedding = reader.take({9, 9});
        v_level_embedding = reader.take({6, 6});
        v_position_embedding = reader.take({9, 9});
        v_cell_encoder1_weight = reader.take({v_channels * 4, TYPED_NUM_PLANES});
        v_cell_encoder1_bias = reader.take({v_channels * 4});
        v_cell_encoder2_weight = reader.take({v_channels, v_channels * 4});
        v_cell_encoder2_bias = reader.take({v_channels});
        v_trunk_weight = reader.take({v_channels, v_channels, 3, 3});
        v_trunk_norm_weight = reader.take({v_channels});
        v_trunk_norm_bias = reader.take({v_channels});
        for (int i = 0; i < num_blocks; ++i) {
            ConvNeXtBlock block;
            block.channels = v_channels;
            block.kernel_size = kernel_size;
            block.global_context = global_context;
            block.residual_branch_scale = branch_scale;
            block.layer_scale = reader.take({v_channels});
            block.depthwise_weight = reader.take({v_channels, 1, kernel_size, kernel_size});
            block.depthwise_bias = reader.take({v_channels});
            block.norm_weight = reader.take({v_channels});
            block.norm_bias = reader.take({v_channels});
            block.pointwise1_weight = reader.take({v_channels * 4, v_channels});
            block.pointwise1_bias = reader.take({v_channels * 4});
            block.pointwise2_weight = reader.take({v_channels, v_channels * 4});
            block.pointwise2_bias = reader.take({v_channels});
            if (global_context) {
                block.gc1_weight = reader.take({v_gc_hidden, v_channels * 2});
                block.gc1_bias = reader.take({v_gc_hidden});
                block.gc2_weight = reader.take({v_channels, v_gc_hidden});
                block.gc2_bias = reader.take({v_channels});
            }
            v_blocks.push_back(move(block));
        }
        if (grid_attention) {
            v_grid_attn.channels = v_channels;
            v_grid_attn.residual_branch_scale = branch_scale;
            v_grid_attn.norm_weight = reader.take({v_channels});
            v_grid_attn.norm_bias = reader.take({v_channels});
            v_grid_attn.qkv_weight = reader.take({v_channels * 3, v_channels});
            v_grid_attn.qkv_bias = reader.take({v_channels * 3});
            v_grid_attn.proj_weight = reader.take({v_channels, v_channels});
            v_grid_attn.proj_bias = reader.take({v_channels});
            v_grid_attn.layer_scale = reader.take({v_channels});
        }
        const int PLAYER_EMB = v_channels / MAX_PLAYERS > 8 ? v_channels / MAX_PLAYERS : 8;
        v_cplayer_weight = reader.take({PLAYER_EMB, 5});
        v_cplayer_bias = reader.take({PLAYER_EMB});
        v_cenc_weight = reader.take({v_channels, MAX_PLAYERS * PLAYER_EMB});
        v_cenc_bias = reader.take({v_channels});
        v_mlp1_weight = reader.take({v_channels * 2, v_channels * 3 + NUM_PLANES * 2});
        v_mlp1_bias = reader.take({v_channels * 2});
        v_mlp2_weight = reader.take({v_channels * 2, v_channels * 2});
        v_mlp2_bias = reader.take({v_channels * 2});
        v_readout_weight = reader.take({1, v_channels * 2});
        v_readout_gain = reader.take({1});
        mean = reader.take({1, NUM_PLANES, 1, 1});
        invstd = reader.take({1, NUM_PLANES, 1, 1});"""
    assert old_load_tail in source
    source = source.replace(old_load_tail, new_load_tail, 1)

    old_forward_end = """        Tensor res_logits = (qlinear(k, readout_weight) * readout_gain).squeeze(-1);
        return (dot_logits + res_logits).reshape({input.size(0), N * N});
    }
};"""
    new_forward_end = """        Tensor res_logits = (qlinear(k, readout_weight) * readout_gain).squeeze(-1);
        return (dot_logits + res_logits).reshape({input.size(0), N * N});
    }
    Tensor forward_value(const Tensor& input, const Tensor& critic_features) const {
        Tensor raw = input.to(torch::kFloat32);
        Tensor x_norm = (raw - mean) * invstd;
        Tensor owner = x_norm.slice(1, 1, 10).permute({0, 2, 3, 1});
        Tensor level_source = x_norm.slice(1, 10, 15);
        Tensor level_zero = 1.0 - level_source.sum(1, true);
        Tensor level = torch::cat({level_zero, level_source}, 1).permute({0, 2, 3, 1});
        Tensor position_source = x_norm.slice(1, 15, 23);
        Tensor position_zero = 1.0 - position_source.sum(1, true);
        Tensor position = torch::cat({position_zero, position_source}, 1).permute({0, 2, 3, 1});
        owner = torch::matmul(owner, v_owner_embedding).permute({0, 3, 1, 2});
        level = torch::matmul(level, v_level_embedding).permute({0, 3, 1, 2});
        position = torch::matmul(position, v_position_embedding).permute({0, 3, 1, 2});
        Tensor x = torch::cat(
            {x_norm.slice(1, 0, 1), owner, level, position, x_norm.slice(1, 23)}, 1
        );
        x = x.permute({0, 2, 3, 1});
        x = torch::gelu(qlinear(x, v_cell_encoder1_weight, v_cell_encoder1_bias));
        x = qlinear(x, v_cell_encoder2_weight, v_cell_encoder2_bias);
        x = x.permute({0, 3, 1, 2});
        x = group_norm(
            conv2d(x, v_trunk_weight, Tensor(), 1, 1), v_trunk_norm_weight, v_trunk_norm_bias, v_groups, v_channels
        );
        x = torch::relu(x);
        for (const auto& block : v_blocks) x = block.forward(x);
        if (grid_attention) x = v_grid_attn.forward(x);
        Tensor avg_h = x.mean({2, 3});
        Tensor max_h = x.amax({2, 3});
        Tensor plane_mean = x_norm.mean({2, 3});
        Tensor plane_max = x_norm.amax({2, 3});
        Tensor c_emb = torch::relu(
            qlinear(critic_features.to(torch::kFloat32), v_cplayer_weight, v_cplayer_bias)
        ).flatten(1);
        Tensor c_feat = torch::relu(qlinear(c_emb, v_cenc_weight, v_cenc_bias));
        Tensor feat = torch::cat({avg_h, max_h, plane_mean, plane_max, c_feat}, 1);
        feat = torch::relu(qlinear(feat, v_mlp1_weight, v_mlp1_bias));
        feat = torch::relu(qlinear(feat, v_mlp2_weight, v_mlp2_bias));
        return (qlinear(feat, v_readout_weight) * v_readout_gain).squeeze(-1);
    }
};"""
    assert old_forward_end in source
    source = source.replace(old_forward_end, new_forward_end, 1)

    # Also forward_value on Q4Ensemble
    old_ens_end = """        return acc;
    }
};"""
    new_ens_end = """        return acc;
    }
    Tensor forward_value(const Tensor& input, const Tensor& critic_features) const {
        return models[0].forward_value(input, critic_features);
    }
};"""
    assert old_ens_end in source
    source = source.replace(old_ens_end, new_ens_end, 1)

    # 3. Replace choose_action with batched 1-step Expectimax search using ValueNetwork
    search_helpers = f"""
constexpr double SEARCH_GAMMA = {gamma:.8f};
constexpr double SEARCH_REWARD_STD = {reward_std:.10f};
constexpr int SEARCH_TOP_K = {top_k};
constexpr int SEARCH_NUM_SAMPLES = {num_samples};
constexpr int SEARCH_CHILD_PF = {child_pf_particles};
constexpr double SEARCH_POLICY_WEIGHT = {policy_weight:.8f};
constexpr double SEARCH_SKIP_PROB = {skip_prob:.8f};
constexpr int SEARCH_TIME_LIMIT_MS = {time_limit_ms};
constexpr double SEARCH_TWO_STEP_GAP = {two_step_tie_gap:.8f};
constexpr int SEARCH_TWO_STEP_K = {two_step_k};
constexpr double SEARCH_TWO_STEP_WEIGHT = {two_step_weight:.8f};
constexpr double SEARCH_THREE_STEP_GAP = {three_step_tie_gap:.8f};
constexpr int SEARCH_POLICY_TTA = {policy_tta};
constexpr int SEARCH_VALUE_TTA = {value_tta};
constexpr double SEARCH_POLICY_TEMP = {policy_temp:.6f};
constexpr bool SEARCH_ADAPTIVE_MU_M6 = {"true" if mu_enable_m6 else "false"};
constexpr bool SEARCH_ADAPTIVE_MU_U1M4 = {"true" if mu_enable_u1m4 else "false"};
constexpr bool SEARCH_DIRECT_FINAL = {"true" if direct_final_score else "false"};
constexpr bool SEARCH_LOG_STATS = {"true" if search_stats else "false"};
auto g_start_time = chrono::steady_clock::now();

struct SearchStats {{
    int policy_calls = 0;
    int value_calls = 0;
    int search_turns = 0;
    int one_step_turns = 0;
    int two_step_turns = 0;
    int three_step_turns = 0;
    int time_skip_turns = 0;
    int time_throttle_turns = 0;
    int total_candidates = 0;
    int total_samples = 0;
}} g_search_stats;

double official_score_f64(const State& st) {{
    auto sc = player_scores(st);
    double s0 = sc[0];
    double max_ai = 0.0;
    for (int p = 1; p < st.m; ++p) max_ai = max(max_ai, static_cast<double>(sc[p]));
    return 1e5 * log2(1.0 + s0 / max(max_ai, 1.0));
}}

State simulate_step(const State& st, const vector<pair<int, int>>& moves) {{
    State ns = st;
    ns.turn += 1;
    array<int, N * N> move_counts{{}};
    for (int p = 0; p < st.m; ++p) {{
        move_counts[moves[p].first * N + moves[p].second] += 1;
    }}
    array<bool, MAX_PLAYERS> collected{{}};
    for (int p = 0; p < st.m; ++p) {{
        auto [x, y] = moves[p];
        if (move_counts[x * N + y] >= 2 && ns.owner[x][y] != p) {{
            collected[p] = true;
        }}
    }}
    for (int p = 0; p < st.m; ++p) {{
        if (collected[p]) continue;
        auto [x, y] = moves[p];
        int owner = ns.owner[x][y];
        if (owner == -1) {{
            ns.owner[x][y] = p;
            ns.level[x][y] = 1;
        }} else if (owner == p) {{
            if (ns.level[x][y] < ns.u) ns.level[x][y] += 1;
        }} else {{
            ns.level[x][y] -= 1;
            if (ns.level[x][y] == 0) {{
                ns.owner[x][y] = p;
                ns.level[x][y] = 1;
            }} else {{
                collected[p] = true;
            }}
        }}
    }}
    for (int p = 0; p < st.m; ++p) {{
        ns.pos[p] = collected[p] ? st.pos[p] : moves[p];
    }}
    return ns;
}}

torch::Tensor build_critic_features(
    const State& st,
    const vector<ParticleFilterSmc>& pfilters
) {{
    if (SEARCH_DIRECT_FINAL) {{
        return torch::zeros({{1, MAX_PLAYERS, 5}}, torch::kFloat32);
    }}
    auto scores = player_scores(st);
    auto mapped = player_id_map(scores, st.m);
    vector<float> cf(MAX_PLAYERS * 5, 0.0f);
    for (int p = 1; p < st.m; ++p) {{
        int mp = mapped[p];
        if (mp < 0 || mp >= MAX_PLAYERS) continue;
        Particle mean = pfilters[p - 1].mean();
        cf[mp * 5 + 0] = static_cast<float>(mean.wa);
        cf[mp * 5 + 1] = static_cast<float>(mean.wb);
        cf[mp * 5 + 2] = static_cast<float>(mean.wc);
        cf[mp * 5 + 3] = static_cast<float>(mean.wd);
        cf[mp * 5 + 4] = static_cast<float>(mean.eps);
    }}
    return torch::from_blob(cf.data(), {{1, MAX_PLAYERS, 5}}, torch::kFloat32).clone();
}}

torch::Tensor apply_d4_planes(const torch::Tensor& p, int sym, int pos0_x, int pos0_y) {{
    if (sym == 0) return p;
    torch::Tensor t = p;
    int nx = pos0_x, ny = pos0_y;
    if (sym & 4) {{ t = t.transpose(2, 3); swap(nx, ny); }}
    if (sym & 1) {{ t = t.flip({{2}}); nx = N - 1 - nx; }}
    if (sym & 2) {{ t = t.flip({{3}}); ny = N - 1 - ny; }}
    t = t.contiguous();
    t.select(1, PLANE_X_NORM).copy_(p.select(1, PLANE_X_NORM));
    t.select(1, PLANE_Y_NORM).copy_(p.select(1, PLANE_Y_NORM));
    t.select(1, PLANE_POS0_X_NORM).fill_(static_cast<float>(nx) / 9.0f);
    t.select(1, PLANE_POS0_Y_NORM).fill_(static_cast<float>(ny) / 9.0f);
    return t;
}}

torch::Tensor apply_d4_spatial(const torch::Tensor& a, int sym) {{
    if (sym == 0) return a;
    torch::Tensor t = a;
    if (sym & 4) t = t.transpose(2, 3);
    if (sym & 1) t = t.flip({{2}});
    if (sym & 2) t = t.flip({{3}});
    return t.contiguous();
}}

torch::Tensor inv_d4_grid2d(const torch::Tensor& g, int sym) {{
    if (sym == 0) return g;
    torch::Tensor t = g;
    if (sym & 2) t = t.flip({{1}});
    if (sym & 1) t = t.flip({{0}});
    if (sym & 4) t = t.transpose(0, 1);
    return t.contiguous();
}}

torch::Tensor forward_policy_tta(
    Q4Ensemble& module,
    const torch::Tensor& input,
    const torch::Tensor& action_features,
    pair<int, int> pos0,
    int folds
) {{
    if (folds <= 1) {{
        return module.forward(input, action_features).reshape({{N * N}}).contiguous();
    }}
    static constexpr int kSyms2[2] = {{0, 3}};
    static constexpr int kSyms4[4] = {{0, 1, 2, 3}};
    static constexpr int kSyms8[8] = {{0, 1, 2, 3, 4, 5, 6, 7}};
    const int* syms = (folds == 2) ? kSyms2 : (folds == 4 ? kSyms4 : kSyms8);
    int f = (folds == 2) ? 2 : (folds == 4 ? 4 : 8);
    vector<torch::Tensor> ps, afs;
    ps.reserve(f);
    afs.reserve(f);
    for (int i = 0; i < f; ++i) {{
        ps.push_back(apply_d4_planes(input, syms[i], pos0.first, pos0.second));
        afs.push_back(apply_d4_spatial(action_features, syms[i]));
    }}
    torch::Tensor batch_logits = module.forward(torch::cat(ps, 0), torch::cat(afs, 0)).reshape({{f, N, N}});
    torch::Tensor acc = torch::zeros({{N, N}}, torch::kFloat32);
    for (int i = 0; i < f; ++i) {{
        acc = acc + inv_d4_grid2d(batch_logits.select(0, i), syms[i]);
    }}
    return (acc / static_cast<float>(f)).reshape({{N * N}}).contiguous();
}}

torch::Tensor forward_value_tta(
    Q4Ensemble& module,
    const vector<torch::Tensor>& planes_list,
    const vector<torch::Tensor>& cf_list,
    const vector<pair<int, int>>& pos0_list,
    int folds
) {{
    if (folds <= 1) {{
        return module.forward_value(
            torch::cat(planes_list, 0),
            torch::cat(cf_list, 0)
        ).to(torch::kFloat32).contiguous();
    }}
    static constexpr int kSyms2[2] = {{0, 3}};
    static constexpr int kSyms4[4] = {{0, 1, 2, 3}};
    static constexpr int kSyms8[8] = {{0, 1, 2, 3, 4, 5, 6, 7}};
    const int* syms = (folds == 2) ? kSyms2 : (folds == 4 ? kSyms4 : kSyms8);
    int f = (folds == 2) ? 2 : (folds == 4 ? 4 : 8);
    const size_t batch_n = planes_list.size();
    vector<torch::Tensor> all_planes, all_cfs;
    all_planes.reserve(batch_n * f);
    all_cfs.reserve(batch_n * f);
    for (int i = 0; i < f; ++i) {{
        for (size_t b = 0; b < batch_n; ++b) {{
            all_planes.push_back(
                apply_d4_planes(planes_list[b], syms[i], pos0_list[b].first, pos0_list[b].second)
            );
            all_cfs.push_back(cf_list[b]);
        }}
    }}
    torch::Tensor vals = module.forward_value(
        torch::cat(all_planes, 0),
        torch::cat(all_cfs, 0)
    ).to(torch::kFloat32).reshape({{f, static_cast<int64_t>(batch_n)}});
    return vals.mean(0).contiguous();
}}

pair<int, int> choose_action(
    Q4Ensemble& module,
    const State& st,
    const vector<ParticleFilterSmc>& pfilters,
    mt19937& rng
) {{
    vector<pair<int, int>> candidates = get_candidates(st, 0);
    if (candidates.empty()) return st.pos[0];
    if (candidates.size() == 1) return candidates[0];
    torch::NoGradGuard no_grad;
    auto [input, action_features] = encode(st, candidates, pfilters);
    if constexpr (SEARCH_LOG_STATS) g_search_stats.policy_calls += SEARCH_POLICY_TTA;
    torch::Tensor logits = forward_policy_tta(module, input, action_features, st.pos[0], SEARCH_POLICY_TTA);
    auto acc = logits.accessor<float, 1>();

    vector<pair<float, pair<int, int>>> scored;
    scored.reserve(candidates.size());
    float max_logit = -numeric_limits<float>::infinity();
    for (auto xy : candidates) {{
        float l = acc[xy.first * N + xy.second] / static_cast<float>(SEARCH_POLICY_TEMP);
        max_logit = max(max_logit, l);
        scored.push_back({{l, xy}});
    }}
    sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {{
        return a.first > b.first;
    }});
    double sum_exp = 0.0;
    for (const auto& [l, _] : scored) sum_exp += exp(static_cast<double>(l - max_logit));
    double top1_prob = exp(static_cast<double>(scored[0].first - max_logit)) / sum_exp;

    int eff_top_k = SEARCH_TOP_K;
    int eff_num_samples = max(SEARCH_NUM_SAMPLES, 1);
    double eff_policy_weight = SEARCH_POLICY_WEIGHT;
    double eff_skip_prob = SEARCH_SKIP_PROB;
    int eff_time_limit_ms = SEARCH_TIME_LIMIT_MS;
    double eff_two_step_gap = SEARCH_TWO_STEP_GAP;
    int eff_two_step_k = SEARCH_TWO_STEP_K;
    double eff_two_step_weight = SEARCH_TWO_STEP_WEIGHT;
    if (SEARCH_ADAPTIVE_MU_M6 && st.m >= 6) {{
        eff_policy_weight *= 1.35;
        eff_skip_prob = min(eff_skip_prob, 0.72);
        eff_two_step_gap *= 0.80;
        eff_two_step_weight *= 0.75;
    }}
    if (SEARCH_ADAPTIVE_MU_U1M4 && st.u == 1 && st.m <= 4) {{
        eff_num_samples = min(5, eff_num_samples + 1);
    }}

    auto elapsed_ms = chrono::duration_cast<chrono::milliseconds>(
        chrono::steady_clock::now() - g_start_time
    ).count();
    int remaining_turns = max(1, T - st.turn);
    long long remaining_ms = static_cast<long long>(eff_time_limit_ms) - elapsed_ms;
    // Reserve ~5ms/turn for policy+PF on remaining turns; pace search across all 100 turns.
    long long search_budget_ms = remaining_ms - static_cast<long long>(remaining_turns) * 5;
    if (eff_top_k <= 1 || top1_prob >= eff_skip_prob) {{
        return scored[0].second;
    }}
    if (search_budget_ms <= 0) {{
        if constexpr (SEARCH_LOG_STATS) g_search_stats.time_skip_turns += 1;
        return scored[0].second;
    }}
    double ms_per_turn = static_cast<double>(search_budget_ms) / static_cast<double>(remaining_turns);
    int active_top_k = eff_top_k;
    int active_samples = eff_num_samples;
    if (ms_per_turn < 2.5) {{
        if constexpr (SEARCH_LOG_STATS) g_search_stats.time_skip_turns += 1;
        return scored[0].second;
    }} else if (ms_per_turn < 6.0) {{
        if constexpr (SEARCH_LOG_STATS) g_search_stats.time_throttle_turns += 1;
        active_top_k = min(active_top_k, 3);
        active_samples = min(active_samples, 3);
    }}

    // Build enemy move samples from PF predictive distributions
    vector<array<float, N * N>> enemy_dists(st.m);
    vector<vector<pair<float, pair<int, int>>>> enemy_top(st.m);
    for (int p = 1; p < st.m; ++p) {{
        enemy_dists[p] = pfilters[p - 1].predictive_distribution(st, p);
        auto ecands = get_candidates(st, p);
        for (auto xy : ecands) {{
            enemy_top[p].push_back({{enemy_dists[p][xy.first * N + xy.second], xy}});
        }}
        sort(enemy_top[p].begin(), enemy_top[p].end(), [](const auto& a, const auto& b) {{
            return a.first > b.first;
        }});
    }}

    // Build top-S most probable joint enemy move vectors (deterministic, exact probability weighted)
    vector<vector<pair<int, int>>> unique_enemy_samples;
    vector<double> sample_weights;
    vector<pair<int, int>> map_moves(st.m);
    double map_log_prob = 0.0;
    for (int p = 1; p < st.m; ++p) {{
        if (enemy_top[p].empty()) {{
            map_moves[p] = st.pos[p];
        }} else {{
            map_moves[p] = enemy_top[p][0].second;
            map_log_prob += log(max(static_cast<double>(enemy_top[p][0].first), 1e-6));
        }}
    }}
    unique_enemy_samples.push_back(map_moves);
    sample_weights.push_back(exp(map_log_prob));

    if (active_samples > 1) {{
        // Rank single-enemy deviations (p, rank>=1) by exact joint probability ratio prob(p, r) / prob(p, 0)
        struct Dev {{ double ratio; int p; int r; }};
        vector<Dev> devs;
        for (int p = 1; p < st.m; ++p) {{
            if (enemy_top[p].size() <= 1) continue;
            double p0 = max(static_cast<double>(enemy_top[p][0].first), 1e-6);
            int rmax = min(static_cast<int>(enemy_top[p].size()), 3);
            for (int r = 1; r < rmax; ++r) {{
                double pr = static_cast<double>(enemy_top[p][r].first);
                if (pr >= 0.05) devs.push_back({{pr / p0, p, r}});
            }}
        }}
        sort(devs.begin(), devs.end(), [](const Dev& a, const Dev& b) {{
            return a.ratio > b.ratio;
        }});
        int take = min(static_cast<int>(devs.size()), active_samples - 1);
        for (int i = 0; i < take; ++i) {{
            auto alt = map_moves;
            alt[devs[i].p] = enemy_top[devs[i].p][devs[i].r].second;
            unique_enemy_samples.push_back(move(alt));
            sample_weights.push_back(exp(map_log_prob) * devs[i].ratio);
        }}
    }}
    double total_sample_weight = 0.0;
    for (double w : sample_weights) total_sample_weight += w;
    if (total_sample_weight <= 0.0) total_sample_weight = 1.0;

    if (st.turn == T - 1) {{
        // Final turn: evaluate ALL legal candidates with exact terminal score (zero ValueNet calls!)
        int best_ci = 0;
        double best_sc = -numeric_limits<double>::infinity();
        for (int ci = 0; ci < static_cast<int>(scored.size()); ++ci) {{
            double sc_sum = 0.0;
            for (size_t u = 0; u < unique_enemy_samples.size(); ++u) {{
                auto moves = unique_enemy_samples[u];
                moves[0] = scored[ci].second;
                State ns = simulate_step(st, moves);
                sc_sum += sample_weights[u] * official_score_f64(ns);
            }}
            if (sc_sum > best_sc) {{
                best_sc = sc_sum;
                best_ci = ci;
            }}
        }}
        return scored[best_ci].second;
    }}

    int k_limit = min(static_cast<int>(scored.size()), active_top_k);
    vector<pair<float, pair<int, int>>> top_actions;
    for (int i = 0; i < k_limit; ++i) {{
        double p_i = exp(static_cast<double>(scored[i].first - max_logit)) / sum_exp;
        if (i == 0 || p_i >= 0.02) top_actions.push_back(scored[i]);
    }}
    if (top_actions.size() <= 1) return top_actions[0].second;

    double cur_score = official_score_f64(st);
    vector<torch::Tensor> batch_planes;
    vector<torch::Tensor> batch_cf;
    vector<pair<int, int>> batch_pos0;
    struct EvalMeta {{ int ai; double imm; double weight; }};
    vector<EvalMeta> eval_meta;
    batch_planes.reserve(top_actions.size() * unique_enemy_samples.size());
    batch_cf.reserve(top_actions.size() * unique_enemy_samples.size());
    batch_pos0.reserve(top_actions.size() * unique_enemy_samples.size());

    vector<double> action_q_sum(top_actions.size(), 0.0);
    for (int ai = 0; ai < static_cast<int>(top_actions.size()); ++ai) {{
        for (size_t u = 0; u < unique_enemy_samples.size(); ++u) {{
            auto moves = unique_enemy_samples[u];
            double w = sample_weights[u];
            moves[0] = top_actions[ai].second;
            State ns = simulate_step(st, moves);
            if (ns.turn >= 100) {{
                if (SEARCH_DIRECT_FINAL) {{
                    action_q_sum[ai] += w * (official_score_f64(ns) / 100000.0);
                }} else {{
                    action_q_sum[ai] += w * ((official_score_f64(ns) - cur_score) / (100000.0 * SEARCH_REWARD_STD));
                }}
            }} else {{
                double imm = SEARCH_DIRECT_FINAL
                    ? 0.0
                    : (official_score_f64(ns) - cur_score) / (100000.0 * SEARCH_REWARD_STD);
                auto ncands = get_candidates(ns, 0);
                auto [nplanes, _naf] = encode(ns, ncands, pfilters, SEARCH_CHILD_PF, false);
                batch_planes.push_back(nplanes);
                batch_cf.push_back(build_critic_features(ns, pfilters));
                batch_pos0.push_back(ns.pos[0]);
                eval_meta.push_back({{ai, imm, w}});
            }}
        }}
    }}

    if (!batch_planes.empty()) {{
        if constexpr (SEARCH_LOG_STATS) {{
            g_search_stats.search_turns += 1;
            g_search_stats.one_step_turns += 1;
            g_search_stats.total_candidates += static_cast<int>(top_actions.size());
            g_search_stats.total_samples += static_cast<int>(unique_enemy_samples.size());
            g_search_stats.value_calls += static_cast<int>(batch_planes.size()) * SEARCH_VALUE_TTA;
        }}
        torch::Tensor vals = forward_value_tta(
            module, batch_planes, batch_cf, batch_pos0, SEARCH_VALUE_TTA
        );
        auto vacc = vals.accessor<float, 1>();
        for (int idx = 0; idx < static_cast<int>(eval_meta.size()); ++idx) {{
            int ai = eval_meta[idx].ai;
            double imm = eval_meta[idx].imm;
            double w = eval_meta[idx].weight;
            if (SEARCH_DIRECT_FINAL) {{
                action_q_sum[ai] += w * static_cast<double>(vacc[idx]);
            }} else {{
                action_q_sum[ai] += w * (imm + SEARCH_GAMMA * static_cast<double>(vacc[idx]));
            }}
        }}
    }}

    vector<pair<double, int>> ranked_actions;
    ranked_actions.reserve(top_actions.size());
    for (int ai = 0; ai < static_cast<int>(top_actions.size()); ++ai) {{
        double q_mean = action_q_sum[ai] / total_sample_weight;
        double log_pi = static_cast<double>(top_actions[ai].first - max_logit) - log(sum_exp);
        ranked_actions.push_back({{q_mean + eff_policy_weight * log_pi, ai}});
    }}
    sort(ranked_actions.begin(), ranked_actions.end(), [](const auto& a, const auto& b) {{
        return a.first > b.first;
    }});

    // Optional 2-step (+ 3-step) Expectimax refinement for top-K2 close actions
    if (eff_two_step_gap > 0.0 && ranked_actions.size() >= 2
        && (ranked_actions[0].first - ranked_actions[1].first) < eff_two_step_gap
        && ms_per_turn > 4.5 && st.turn <= 98 && !SEARCH_DIRECT_FINAL) {{
        int k2 = min(static_cast<int>(ranked_actions.size()), max(2, eff_two_step_k));
        if (ms_per_turn < 7.0) k2 = 2;
        if constexpr (SEARCH_LOG_STATS) {{
            g_search_stats.two_step_turns += 1;
            g_search_stats.policy_calls += k2;
        }}
        vector<int> ais(k2);
        vector<State> s1_states;
        vector<vector<pair<int, int>>> s1_cands;
        vector<torch::Tensor> p1_planes, p1_afs;
        vector<double> imm1s;
        for (int j = 0; j < k2; ++j) {{
            ais[j] = ranked_actions[j].second;
            auto mv = map_moves;
            mv[0] = top_actions[ais[j]].second;
            State ns1 = simulate_step(st, mv);
            double imm1 = (official_score_f64(ns1) - cur_score) / (100000.0 * SEARCH_REWARD_STD);
            auto c1 = get_candidates(ns1, 0);
            auto [pl1, af1] = encode(ns1, c1, pfilters, SEARCH_CHILD_PF, true);
            s1_states.push_back(move(ns1));
            s1_cands.push_back(move(c1));
            p1_planes.push_back(move(pl1));
            p1_afs.push_back(move(af1));
            imm1s.push_back(imm1);
        }}
        torch::Tensor l1 = module.forward(torch::cat(p1_planes, 0), torch::cat(p1_afs, 0))
            .reshape({{k2, N * N}}).contiguous();
        auto l1_acc = l1.accessor<float, 2>();
        vector<State> s2_states;
        vector<torch::Tensor> p2_planes, p2_cfs;
        vector<pair<int, int>> p2_pos0;
        vector<double> q2_base(k2, 0.0);
        vector<int> eval2_j;
        for (int j = 0; j < k2; ++j) {{
            const State& ns1 = s1_states[j];
            pair<int, int> best_mv2 = ns1.pos[0];
            float best_l = -numeric_limits<float>::infinity();
            for (auto xy : s1_cands[j]) {{
                float lv = l1_acc[j][xy.first * N + xy.second];
                if (lv > best_l) {{ best_l = lv; best_mv2 = xy; }}
            }}
            vector<pair<int, int>> mv2(ns1.m);
            mv2[0] = best_mv2;
            for (int p = 1; p < ns1.m; ++p) {{
                auto ed = pfilters[p - 1].predictive_distribution(ns1, p, SEARCH_CHILD_PF);
                auto ec = get_candidates(ns1, p);
                pair<int, int> bm = ns1.pos[p];
                float bp = -1.0f;
                for (auto xy : ec) {{
                    float pr = ed[xy.first * N + xy.second];
                    if (pr > bp) {{ bp = pr; bm = xy; }}
                }}
                mv2[p] = bm;
            }}
            State ns2 = simulate_step(ns1, mv2);
            double imm2 = (official_score_f64(ns2) - official_score_f64(ns1)) / (100000.0 * SEARCH_REWARD_STD);
            q2_base[j] = imm1s[j] + SEARCH_GAMMA * imm2;
            if (ns2.turn < 100) {{
                auto c2 = get_candidates(ns2, 0);
                auto [pl2, _af2] = encode(ns2, c2, pfilters, SEARCH_CHILD_PF, false);
                p2_planes.push_back(move(pl2));
                p2_cfs.push_back(build_critic_features(ns2, pfilters));
                p2_pos0.push_back(ns2.pos[0]);
                eval2_j.push_back(j);
            }}
            s2_states.push_back(move(ns2));
        }}
        vector<double> q2_full = q2_base;
        if (!p2_planes.empty()) {{
            if constexpr (SEARCH_LOG_STATS) {{
                g_search_stats.value_calls += static_cast<int>(p2_planes.size()) * SEARCH_VALUE_TTA;
            }}
            torch::Tensor v2 = forward_value_tta(
                module, p2_planes, p2_cfs, p2_pos0, SEARCH_VALUE_TTA
            );
            auto v2_acc = v2.accessor<float, 1>();
            for (size_t idx = 0; idx < eval2_j.size(); ++idx) {{
                int j = eval2_j[idx];
                q2_full[j] += SEARCH_GAMMA * SEARCH_GAMMA * static_cast<double>(v2_acc[idx]);
            }}
        }}
        vector<pair<double, int>> ranked2;
        ranked2.reserve(k2);
        for (int j = 0; j < k2; ++j) {{
            double log_pi = static_cast<double>(top_actions[ais[j]].first - max_logit) - log(sum_exp);
            double sc2 = (1.0 - eff_two_step_weight) * ranked_actions[j].first
                + eff_two_step_weight * (q2_full[j] + eff_policy_weight * log_pi);
            ranked2.push_back({{sc2, j}});
        }}
        sort(ranked2.begin(), ranked2.end(), [](const auto& a, const auto& b) {{
            return a.first > b.first;
        }});

        // Optional 3-step tie-breaker on top-2 from 2-step
        if (SEARCH_THREE_STEP_GAP > 0.0 && ranked2.size() >= 2
            && (ranked2[0].first - ranked2[1].first) < SEARCH_THREE_STEP_GAP
            && ms_per_turn > 7.5 && st.turn <= 96) {{
            int j0 = ranked2[0].second;
            int j1 = ranked2[1].second;
            int pair_js[2] = {{j0, j1}};
            if constexpr (SEARCH_LOG_STATS) {{
                g_search_stats.three_step_turns += 1;
                g_search_stats.policy_calls += 2;
            }}
            vector<vector<pair<int, int>>> s2_cands;
            vector<torch::Tensor> p2p_planes, p2p_afs;
            for (int r = 0; r < 2; ++r) {{
                const State& ns2 = s2_states[pair_js[r]];
                auto c2 = get_candidates(ns2, 0);
                auto [pl2, af2] = encode(ns2, c2, pfilters, SEARCH_CHILD_PF, true);
                s2_cands.push_back(move(c2));
                p2p_planes.push_back(move(pl2));
                p2p_afs.push_back(move(af2));
            }}
            torch::Tensor l2 = module.forward(torch::cat(p2p_planes, 0), torch::cat(p2p_afs, 0))
                .reshape({{2, N * N}}).contiguous();
            auto l2_acc = l2.accessor<float, 2>();
            vector<torch::Tensor> p3_planes, p3_cfs;
            vector<pair<int, int>> p3_pos0;
            vector<double> q3_val(2, 0.0);
            vector<int> eval3_r;
            for (int r = 0; r < 2; ++r) {{
                int j = pair_js[r];
                const State& ns2 = s2_states[j];
                pair<int, int> best_mv3 = ns2.pos[0];
                float best_l = -numeric_limits<float>::infinity();
                for (auto xy : s2_cands[r]) {{
                    float lv = l2_acc[r][xy.first * N + xy.second];
                    if (lv > best_l) {{ best_l = lv; best_mv3 = xy; }}
                }}
                vector<pair<int, int>> mv3(ns2.m);
                mv3[0] = best_mv3;
                for (int p = 1; p < ns2.m; ++p) {{
                    auto ed = pfilters[p - 1].predictive_distribution(ns2, p, SEARCH_CHILD_PF);
                    auto ec = get_candidates(ns2, p);
                    pair<int, int> bm = ns2.pos[p];
                    float bp = -1.0f;
                    for (auto xy : ec) {{
                        float pr = ed[xy.first * N + xy.second];
                        if (pr > bp) {{ bp = pr; bm = xy; }}
                    }}
                    mv3[p] = bm;
                }}
                State ns3 = simulate_step(ns2, mv3);
                double imm3 = (official_score_f64(ns3) - official_score_f64(ns2)) / (100000.0 * SEARCH_REWARD_STD);
                q3_val[r] = q2_base[j] + SEARCH_GAMMA * SEARCH_GAMMA * imm3;
                if (ns3.turn < 100) {{
                    auto c3 = get_candidates(ns3, 0);
                    auto [pl3, _af3] = encode(ns3, c3, pfilters, SEARCH_CHILD_PF, false);
                    p3_planes.push_back(move(pl3));
                    p3_cfs.push_back(build_critic_features(ns3, pfilters));
                    p3_pos0.push_back(ns3.pos[0]);
                    eval3_r.push_back(r);
                }}
            }}
            if (!p3_planes.empty()) {{
                if constexpr (SEARCH_LOG_STATS) {{
                    g_search_stats.value_calls += static_cast<int>(p3_planes.size()) * SEARCH_VALUE_TTA;
                }}
                torch::Tensor v3 = forward_value_tta(
                    module, p3_planes, p3_cfs, p3_pos0, SEARCH_VALUE_TTA
                );
                auto v3_acc = v3.accessor<float, 1>();
                for (size_t idx = 0; idx < eval3_r.size(); ++idx) {{
                    int r = eval3_r[idx];
                    q3_val[r] += SEARCH_GAMMA * SEARCH_GAMMA * SEARCH_GAMMA * static_cast<double>(v3_acc[idx]);
                }}
            }}
            double f0 = 0.5 * ranked2[0].first + 0.5 * (q3_val[0] + SEARCH_POLICY_WEIGHT * (static_cast<double>(top_actions[ais[j0]].first - max_logit) - log(sum_exp)));
            double f1 = 0.5 * ranked2[1].first + 0.5 * (q3_val[1] + SEARCH_POLICY_WEIGHT * (static_cast<double>(top_actions[ais[j1]].first - max_logit) - log(sum_exp)));
            return (f1 > f0) ? top_actions[ais[j1]].second : top_actions[ais[j0]].second;
        }}
        return top_actions[ais[ranked2[0].second]].second;
    }}
    return top_actions[ranked_actions[0].second].second;
}}
"""
    # Replace the old choose_action block in source
    start_marker = "pair<int, int> choose_action("
    end_marker = "}  // namespace"
    s_idx = source.index(start_marker)
    e_idx = source.index(end_marker, s_idx)
    source = source[:s_idx] + search_helpers + "\n" + source[e_idx:]

    # Initialize g_start_time at beginning of main()
    source = source.replace(
        "int main() {\n",
        "int main() {\n    g_start_time = chrono::steady_clock::now();\n",
        1,
    )
    if search_stats:
        old_ret = "    return 0;\n}"
        new_ret = (
            '    cerr << "SEARCH_STATS" '
            '<< " m=" << st.m << " u=" << st.u'
            ' << " policy_calls=" << g_search_stats.policy_calls'
            ' << " value_calls=" << g_search_stats.value_calls'
            ' << " search_turns=" << g_search_stats.search_turns'
            ' << " one_step=" << g_search_stats.one_step_turns'
            ' << " two_step=" << g_search_stats.two_step_turns'
            ' << " three_step=" << g_search_stats.three_step_turns'
            ' << " time_skip=" << g_search_stats.time_skip_turns'
            ' << " time_throttle=" << g_search_stats.time_throttle_turns'
            ' << " total_cands=" << g_search_stats.total_candidates'
            ' << " total_samples=" << g_search_stats.total_samples'
            ' << " elapsed_ms=" << chrono::duration_cast<chrono::milliseconds>('
            "chrono::steady_clock::now() - g_start_time).count() << '\\n';\n"
            "    return 0;\n}"
        )
        assert old_ret in source
        source = source.replace(old_ret, new_ret, 1)
    return source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pf-particles", type=int, default=256)
    parser.add_argument("--child-pf-particles", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--policy-weight", type=float, default=0.05)
    parser.add_argument("--skip-prob", type=float, default=0.90)
    parser.add_argument("--time-limit-ms", type=int, default=1650)
    parser.add_argument("--two-step-tie-gap", type=float, default=0.0)
    parser.add_argument("--two-step-k", type=int, default=3)
    parser.add_argument("--two-step-weight", type=float, default=0.65)
    parser.add_argument("--three-step-tie-gap", type=float, default=0.0)
    parser.add_argument("--q8-heads", action="store_true")
    parser.add_argument("--q8-attn", action="store_true")
    parser.add_argument("--policy-tta", type=int, default=1, choices=[1, 2, 4, 8])
    parser.add_argument("--value-tta", type=int, default=1, choices=[1, 2])
    parser.add_argument("--policy-temp", type=float, default=1.0)
    parser.add_argument("--adaptive-mu", action="store_true")
    parser.add_argument(
        "--adaptive-mu-mode",
        choices=["off", "both", "m6_only", "u1m4_only"],
        default=None,
    )
    parser.add_argument("--search-stats", action="store_true")
    args = parser.parse_args()

    config: dict[str, Any] = json.loads((args.run_dir / "config.json").read_text())
    checkpoint_path = (
        args.checkpoint if args.checkpoint is not None else args.run_dir / "checkpoint_latest.pt"
    )
    raw_ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    direct_final = raw_ckpt.get("extras", {}).get("greedy_value_mode") == "direct_final_score"
    packed, reward_std = pack_q4_policy_value(
        checkpoint_path, config, q8_heads=args.q8_heads, q8_attn=args.q8_attn
    )
    encoded = base91_encode(packed)
    raw_critic_ch = int(config.get("model_critic_channels", 0) or 0)
    critic_channels = raw_critic_ch if raw_critic_ch > 0 else int(config["model_channels"])
    cpp = render_q4_search_cpp(
        encoded,
        checkpoint_name=checkpoint_path.name,
        packed_size=len(packed),
        pf_particles=args.pf_particles,
        channels=int(config["model_channels"]),
        blocks=int(config["model_blocks"]),
        critic_channels=critic_channels,
        kernel_size=int(config.get("model_kernel_size", 3)),
        global_context=bool(config.get("model_global_context", False)),
        grid_attention=bool(config.get("model_grid_attention", False)),
        gamma=float(config.get("gamma", 0.99)),
        reward_std=reward_std,
        top_k=args.top_k,
        num_samples=args.num_samples,
        policy_weight=args.policy_weight,
        skip_prob=args.skip_prob,
        time_limit_ms=args.time_limit_ms,
        direct_final_score=direct_final,
        child_pf_particles=args.child_pf_particles,
        two_step_tie_gap=args.two_step_tie_gap,
        two_step_k=args.two_step_k,
        two_step_weight=args.two_step_weight,
        three_step_tie_gap=args.three_step_tie_gap,
        policy_tta=args.policy_tta,
        value_tta=args.value_tta,
        policy_temp=args.policy_temp,
        adaptive_mu=args.adaptive_mu,
        adaptive_mu_mode=args.adaptive_mu_mode,
        search_stats=args.search_stats,
    )
    args.output.write_text(cpp)
    print(f"direct_final_score={direct_final}")
    print(f"q4_pv_packed_bytes={len(packed)}")
    print(f"cpp_bytes={len(cpp.encode('utf-8'))} ({len(cpp.encode('utf-8')) / 1024:.1f} KiB)")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
