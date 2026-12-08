# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import struct
import tempfile
from pathlib import Path
from typing import Any, cast

import torch

from ahcrl.contests.ahc061.encoder import (
    ACTION_FEATURE_DIM,
    CATEGORICAL_EXCLUDED_CHANNELS,
    NUM_PLANES,
)
from ahcrl.contests.ahc061.model import PPOModel
from ahcrl.nn.observation import RunningObservationNormalizer

BASE91_ALPHABET = (
    'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$%&()*+,./:;<=>?@[]^_`{|}~"'
)


def base91_encode(data: bytes) -> str:
    out: list[str] = []
    bit_queue = 0
    bit_count = 0
    for byte in data:
        bit_queue |= byte << bit_count
        bit_count += 8
        if bit_count > 13:
            value = bit_queue & 8191
            if value > 88:
                bit_queue >>= 13
                bit_count -= 13
            else:
                value = bit_queue & 16383
                bit_queue >>= 14
                bit_count -= 14
            out.append(BASE91_ALPHABET[value % 91])
            out.append(BASE91_ALPHABET[value // 91])
    if bit_count:
        out.append(BASE91_ALPHABET[bit_queue % 91])
        if bit_count > 7 or bit_queue > 90:
            out.append(BASE91_ALPHABET[bit_queue // 91])
    return "".join(out)


def c_string_literal_chunks(s: str, *, width: int = 4096) -> str:
    for idx in range(100):
        delim = f"Q{idx}"
        if f'){delim}"' not in s:
            return f'R"{delim}({s}){delim}"'
    chunks = []
    for start in range(0, len(s), width):
        chunk = s[start : start + width]
        chunk = chunk.replace("\\", "\\\\").replace('"', '\\"')
        chunks.append(f'"{chunk}"')
    return "\n".join(chunks)


def load_export_model(checkpoint_path: Path, config: dict[str, object]) -> PPOModel:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("format_version") != 1 or "model" not in checkpoint:
        raise ValueError("checkpoint must use the shared training checkpoint format")
    model = PPOModel(
        channels=int(cast(Any, config["model_channels"])),
        blocks=int(cast(Any, config["model_blocks"])),
        critic_channels=int(cast(Any, config.get("model_critic_channels", 0))),
        kernel_size=int(cast(Any, config.get("model_kernel_size", 3))),
        global_context=bool(config.get("model_global_context", False)),
        grid_attention=bool(config.get("model_grid_attention", False)),
    ).to(dtype=torch.bfloat16)
    if bool(config.get("obs_norm", True)):
        model.observation_normalizer = RunningObservationNormalizer(
            NUM_PLANES,
            float(cast(Any, config.get("obs_norm_epsilon", 1e-8))),
            excluded_channels=CATEGORICAL_EXCLUDED_CHANNELS,
        )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def _q4_tensor_names(model: PPOModel) -> list[str]:
    """Return the actor tensor order used by the C++ reader."""
    names = [
        "policy.input_adapter.embeddings.0.weight",
        "policy.input_adapter.embeddings.1.weight",
        "policy.input_adapter.embeddings.2.weight",
        "policy.cell_encoder.0.weight",
        "policy.cell_encoder.0.bias",
        "policy.cell_encoder.2.weight",
        "policy.cell_encoder.2.bias",
        "policy.trunk.0.weight",
        "policy.trunk.1.weight",
        "policy.trunk.1.bias",
    ]
    for idx in range(3, len(model.policy.trunk)):
        block = model.policy.trunk[idx]
        prefix = f"policy.trunk.{idx}"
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
            "policy.policy.query_mlp.0.weight",
            "policy.policy.query_mlp.0.bias",
            "policy.policy.query_mlp.2.weight",
            "policy.policy.query_mlp.2.bias",
            "policy.policy.query_norm.weight",
            "policy.policy.query_norm.bias",
            "policy.policy.key_mlp.0.weight",
            "policy.policy.key_mlp.0.bias",
            "policy.policy.key_mlp.2.weight",
            "policy.policy.key_mlp.2.bias",
            "policy.policy.rel_proj.weight",
            "policy.policy.rel_proj.bias",
            "policy.policy.key_norm.weight",
            "policy.policy.key_norm.bias",
            "policy.policy.readout.weight",
            "policy.policy.readout.output_gain",
        )
    )
    return names


def _pack_q4_tensors(packed: bytearray, tensors: list[torch.Tensor]) -> None:
    for tensor in tensors:
        values = tensor.reshape(-1)
        n = values.numel()
        if n < 2048:
            packed += b"\x01" + struct.pack("<I", n)
            packed += values.to(torch.float16).numpy().tobytes()
            continue
        packed += b"\x00" + struct.pack("<I", n)
        codes = bytearray()
        scales = bytearray()
        for start in range(0, n, 128):
            group = values[start : start + 128]
            scale = float(group.abs().max()) / 7.0
            if scale == 0.0:
                scale = 1.0
            scales += struct.pack("<e", scale)
            quantized = torch.clamp(torch.round(group / scale), -8, 7).to(torch.int8)
            for index in range(0, quantized.numel(), 2):
                lo = int(quantized[index]) & 15
                hi = int(quantized[index + 1]) & 15 if index + 1 < quantized.numel() else 0
                codes.append(lo | (hi << 4))
        packed += codes + scales


def pack_q4_policy(checkpoint_path: Path, config: dict[str, object]) -> bytes:
    """Pack the actor-only network as symmetric int4, with fp16 group scales.

    The value head is intentionally omitted: the submission only consumes policy
    logits.  Small tensors stay fp16, while larger tensors use 128-value groups.
    """
    model = load_export_model(checkpoint_path, config)
    state_dict = model.state_dict()
    tensor_names = _q4_tensor_names(model)
    missing = [name for name in tensor_names if name not in state_dict]
    if missing:
        raise ValueError("q4 model is missing tensors: " + ", ".join(missing))
    tensors = [state_dict[name].detach().float().contiguous() for name in tensor_names]
    obs_normalizer = model.observation_normalizer
    if obs_normalizer is None:
        raise ValueError("q4 submit requires observation normalization")
    mean, invstd = obs_normalizer.effective_affine()
    mean = mean.detach().float().contiguous()
    invstd = invstd.detach().float().contiguous()

    packed = bytearray(b"AHC061Q4\x04")
    packed += struct.pack("<H", len(tensors))
    _pack_q4_tensors(packed, tensors)
    for tensor in (mean, invstd):
        values = tensor.reshape(-1)
        packed += b"\x01" + struct.pack("<I", values.numel())
        packed += values.to(torch.float16).numpy().tobytes()
    return bytes(packed)


def pack_q4_ensemble(entries: list[tuple[Path, dict[str, object], float]]) -> bytes:
    """Pack 1 or more heterogeneous actor-only Q4 models with weights."""
    packed = bytearray(b"AHC061Q4\x06")
    packed += struct.pack("<H", len(entries))
    for checkpoint_path, config, weight in entries:
        channels = int(cast(Any, config["model_channels"]))
        blocks = int(cast(Any, config["model_blocks"]))
        kernel_size = int(cast(Any, config.get("model_kernel_size", 3)))
        global_context = 1 if bool(config.get("model_global_context", False)) else 0
        grid_attention = 1 if bool(config.get("model_grid_attention", False)) else 0
        payload = pack_q4_policy(checkpoint_path, config)
        packed += struct.pack(
            "<HHBBBfI",
            channels,
            blocks,
            kernel_size,
            global_context,
            grid_attention,
            float(weight),
            len(payload),
        )
        packed += payload
    return bytes(packed)


class _TorchScriptExportWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, x: torch.Tensor, action_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return cast(
            tuple[torch.Tensor, torch.Tensor], self.model(x, action_features=action_features)
        )


def export_torchscript(checkpoint_path: Path, config: dict[str, object]) -> bytes:
    model = load_export_model(checkpoint_path, config)
    wrapper = _TorchScriptExportWrapper(model).eval()
    dummy = torch.zeros((1, NUM_PLANES, 10, 10), dtype=torch.bfloat16)
    dummy_action_features = torch.zeros((1, ACTION_FEATURE_DIM, 10, 10), dtype=torch.bfloat16)
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, (dummy, dummy_action_features), strict=True)
        frozen = torch.jit.freeze(traced)
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        frozen.save(f.name)
        return Path(f.name).read_bytes()


def render_cpp(
    encoded_model: str,
    *,
    checkpoint_name: str,
    torchscript_size: int,
    pf_particles: int,
    temperature: float,
) -> str:
    encoded_chunks = c_string_literal_chunks(encoded_model)
    return f"""#include <ATen/Parallel.h>
#include <torch/script.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace std;

namespace {{

constexpr int N = 10;
constexpr int T = 100;
constexpr int MAX_PLAYERS = 8;
constexpr int MAX_LEVEL = 5;
constexpr int NUM_PLANES = {NUM_PLANES};
constexpr int PF_PARTICLES = {pf_particles};
constexpr double ACTION_TEMPERATURE = {temperature:.17g};
constexpr int ORACLE_PARAMS_PER_PLAYER = 5;
constexpr int PLAYER_AGG_FEATURES = 4;
constexpr int PLANE_M = 24;
constexpr int PLANE_U = 25;
constexpr int PLANE_SCORE_RATIO = 26;
constexpr int PLANE_SCORE_DIFF = 27;
constexpr int PLANE_LEGAL_MASK = 28;
constexpr int PLANE_PLAYER_SCORE_START = 29;
constexpr int PLANE_ORACLE_PARAM_START = PLANE_PLAYER_SCORE_START + MAX_PLAYERS;
constexpr int PLANE_COMP_START = PLANE_ORACLE_PARAM_START + MAX_PLAYERS * ORACLE_PARAMS_PER_PLAYER;
constexpr int PLANE_REACH_START = PLANE_COMP_START + MAX_PLAYERS;
constexpr int PLANE_NEXT_GREEDY_START = PLANE_REACH_START + MAX_PLAYERS;
constexpr int PLANE_DIST_OWNER_START = PLANE_NEXT_GREEDY_START + MAX_PLAYERS;
constexpr int PLANE_DIST_COMP_START = PLANE_DIST_OWNER_START + MAX_PLAYERS;
constexpr int PLANE_DIST_CENTER = PLANE_DIST_COMP_START + MAX_PLAYERS;
constexpr int PLANE_X_NORM = PLANE_DIST_CENTER + 1;
constexpr int PLANE_Y_NORM = PLANE_X_NORM + 1;
constexpr int PLANE_POS0_X_NORM = PLANE_Y_NORM + 1;
constexpr int PLANE_POS0_Y_NORM = PLANE_POS0_X_NORM + 1;
constexpr int PLANE_PLAYER_AGG_START = PLANE_POS0_Y_NORM + 1;
constexpr int ACTION_FEATURE_DIM = 17;
constexpr int PLAYER_AGG_OWNER_LEVEL_SUM = 0;
constexpr int PLAYER_AGG_OWNER_LEVEL_VALUE_SUM = 1;
constexpr int PLAYER_AGG_COMP_LEVEL_SUM = 2;
constexpr int PLAYER_AGG_COMP_LEVEL_VALUE_SUM = 3;

const string kBase91Alphabet =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    "!#$%&()*+,./:;<=>?@[]^_`{{|}}~\\\"";

const string kEncodedModel =
{encoded_chunks};

vector<unsigned char> decode_base91(const string& input) {{
    array<int, 256> decode;
    decode.fill(-1);
    for (int i = 0; i < 91; ++i) {{
        decode[static_cast<unsigned char>(kBase91Alphabet[i])] = i;
    }}

    vector<unsigned char> out;
    int value = -1;
    unsigned int bit_queue = 0;
    int bit_count = 0;
    for (unsigned char ch : input) {{
        int decoded = decode[ch];
        if (decoded < 0) continue;
        if (value < 0) {{
            value = decoded;
        }} else {{
            value += decoded * 91;
            bit_queue |= static_cast<unsigned int>(value) << bit_count;
            bit_count += (value & 8191) > 88 ? 13 : 14;
            do {{
                out.push_back(static_cast<unsigned char>(bit_queue & 255));
                bit_queue >>= 8;
                bit_count -= 8;
            }} while (bit_count > 7);
            value = -1;
        }}
    }}
    if (value >= 0) {{
        out.push_back(static_cast<unsigned char>((bit_queue | (value << bit_count)) & 255));
    }}
    return out;
}}

struct State {{
    int m = 0;
    int u = 0;
    int turn = 0;
    int values[N][N]{{}};
    int owner[N][N]{{}};
    int level[N][N]{{}};
    pair<int, int> pos[MAX_PLAYERS]{{}};
}};

vector<pair<int, int>> get_candidates(const State& st, int player) {{
    vector<pair<int, int>> reachable;
    bool visited[N][N]{{}};
    queue<pair<int, int>> q;
    q.push(st.pos[player]);
    visited[st.pos[player].first][st.pos[player].second] = true;

    constexpr int dx[4] = {{0, 1, 0, -1}};
    constexpr int dy[4] = {{1, 0, -1, 0}};
    while (!q.empty()) {{
        auto [x, y] = q.front();
        q.pop();
        bool ok = true;
        for (int p = 0; p < st.m; ++p) {{
            if (p != player && st.pos[p] == make_pair(x, y)) {{
                ok = false;
                break;
            }}
        }}
        if (ok) reachable.push_back({{x, y}});
        if (st.owner[x][y] != player) continue;
        for (int d = 0; d < 4; ++d) {{
            int nx = x + dx[d];
            int ny = y + dy[d];
            if (0 <= nx && nx < N && 0 <= ny && ny < N && !visited[nx][ny]) {{
                visited[nx][ny] = true;
                q.push({{nx, ny}});
            }}
        }}
    }}
    return reachable;
}}

array<unsigned char, N * N> connected_component_mask(const State& st, int player) {{
    array<unsigned char, N * N> mask{{}};
    auto [sx, sy] = st.pos[player];
    if (st.owner[sx][sy] != player) return mask;

    queue<pair<int, int>> q;
    mask[sx * N + sy] = 1;
    q.push({{sx, sy}});
    constexpr int dx[4] = {{0, 1, 0, -1}};
    constexpr int dy[4] = {{1, 0, -1, 0}};
    while (!q.empty()) {{
        auto [x, y] = q.front();
        q.pop();
        for (int d = 0; d < 4; ++d) {{
            int nx = x + dx[d];
            int ny = y + dy[d];
            bool in_bounds = 0 <= nx && nx < N && 0 <= ny && ny < N;
            if (in_bounds && !mask[nx * N + ny] && st.owner[nx][ny] == player) {{
                mask[nx * N + ny] = 1;
                q.push({{nx, ny}});
            }}
        }}
    }}
    return mask;
}}

array<float, MAX_PLAYERS> player_scores(const State& st) {{
    array<float, MAX_PLAYERS> scores{{}};
    for (int i = 0; i < N; ++i) {{
        for (int j = 0; j < N; ++j) {{
            int p = st.owner[i][j];
            if (p >= 0) scores[p] += static_cast<float>(st.values[i][j] * st.level[i][j]);
        }}
    }}
    return scores;
}}

array<int, MAX_PLAYERS> player_id_map(const array<float, MAX_PLAYERS>& scores, int m) {{
    vector<int> enemies;
    for (int p = 1; p < m; ++p) enemies.push_back(p);
    sort(enemies.begin(), enemies.end(), [&](int a, int b) {{
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    }});
    array<int, MAX_PLAYERS> mapped;
    mapped.fill(0);
    mapped[0] = 0;
    for (int i = 0; i < static_cast<int>(enemies.size()); ++i) mapped[enemies[i]] = i + 1;
    return mapped;
}}

struct Particle {{
    double wa = 0.0;
    double wb = 0.0;
    double wc = 0.0;
    double wd = 0.0;
    double eps = 0.0;
}};

struct SplitMix64 {{
    uint64_t state;
    bool has_spare = false;
    double spare = 0.0;

    explicit SplitMix64(uint64_t seed) : state(seed) {{}}

    uint64_t next_u64() {{
        state += 0x9e3779b97f4a7c15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }}

    double next_f64() {{
        return static_cast<double>(next_u64() >> 11) * (1.0 / static_cast<double>(1ULL << 53));
    }}

    double uniform(double low, double high) {{
        return low + (high - low) * next_f64();
    }}

    double normal() {{
        if (has_spare) {{
            has_spare = false;
            return spare;
        }}
        double u1 = max(next_f64(), numeric_limits<double>::min());
        double u2 = next_f64();
        double radius = sqrt(-2.0 * log(u1));
        double theta = 2.0 * acos(-1.0) * u2;
        spare = radius * sin(theta);
        has_spare = true;
        return radius * cos(theta);
    }}
}};

struct CandSummary {{
    int nc = 0;
    int max_val[4] = {{0, 0, 0, 0}};
    int type_cnt[5] = {{0, 0, 0, 0, 0}};
    int cand_type[N * N]{{}};
    int cand_val[N * N]{{}};
}};

CandSummary summarize_candidates(const State& st, int player, const vector<pair<int, int>>& candidates) {{
    CandSummary cs;
    cs.nc = static_cast<int>(candidates.size());
    for (int i = 0; i < cs.nc; ++i) {{
        int x = candidates[i].first, y = candidates[i].second;
        int owner = st.owner[x][y], level = st.level[x][y];
        int v = st.values[x][y];
        int t = (owner == -1) ? 0 : (owner == player ? (level < st.u ? 1 : 4) : (level == 1 ? 2 : 3));
        cs.cand_type[i] = t;
        cs.cand_val[i] = v;
        if (t < 4 && v > cs.max_val[t]) cs.max_val[t] = v;
    }}
    for (int i = 0; i < cs.nc; ++i) {{
        int t = cs.cand_type[i];
        if (t == 4 || cs.cand_val[i] == cs.max_val[t]) ++cs.type_cnt[t];
    }}
    return cs;
}}

struct ParticleFilterSmc {{
    vector<Particle> particles;
    vector<double> weights;
    SplitMix64 rng;

    ParticleFilterSmc(int n, uint64_t seed) : rng(seed) {{
        n = max(n, 1);
        particles.reserve(n);
        for (int i = 0; i < n; ++i) {{
            particles.push_back(Particle{{
                rng.uniform(0.3, 1.0),
                rng.uniform(0.3, 1.0),
                rng.uniform(0.3, 1.0),
                rng.uniform(0.3, 1.0),
                rng.uniform(0.1, 0.5),
            }});
        }}
        weights.assign(n, 1.0 / static_cast<double>(n));
    }}

    Particle mean() const {{
        Particle m;
        for (int i = 0; i < static_cast<int>(particles.size()); ++i) {{
            m.wa += weights[i] * particles[i].wa;
            m.wb += weights[i] * particles[i].wb;
            m.wc += weights[i] * particles[i].wc;
            m.wd += weights[i] * particles[i].wd;
            m.eps += weights[i] * particles[i].eps;
        }}
        return m;
    }}

    Particle stddev(const Particle& m) const {{
        Particle v;
        for (int i = 0; i < static_cast<int>(particles.size()); ++i) {{
            v.wa += weights[i] * pow(particles[i].wa - m.wa, 2);
            v.wb += weights[i] * pow(particles[i].wb - m.wb, 2);
            v.wc += weights[i] * pow(particles[i].wc - m.wc, 2);
            v.wd += weights[i] * pow(particles[i].wd - m.wd, 2);
            v.eps += weights[i] * pow(particles[i].eps - m.eps, 2);
        }}
        return Particle{{sqrt(max(v.wa, 0.0)), sqrt(max(v.wb, 0.0)), sqrt(max(v.wc, 0.0)),
                        sqrt(max(v.wd, 0.0)), sqrt(max(v.eps, 0.0))}};
    }}

    double ess() const {{
        double sum_sq = 0.0;
        for (double w : weights) sum_sq += w * w;
        return sum_sq <= 0.0 ? 0.0 : 1.0 / sum_sq;
    }}

    void update(const State& st, int player, pair<int, int> observed) {{
        vector<pair<int, int>> candidates = get_candidates(st, player);
        auto it = find(candidates.begin(), candidates.end(), observed);
        if (it == candidates.end() || candidates.empty()) return;
        int obs_idx = static_cast<int>(it - candidates.begin());
        CandSummary cs = summarize_candidates(st, player, candidates);
        int obs_t = cs.cand_type[obs_idx];
        bool obs_can_win = (obs_t == 4) || (cs.cand_val[obs_idx] == cs.max_val[obs_t]);
        double inv_nc = 1.0 / static_cast<double>(cs.nc);

        vector<double> logs;
        logs.reserve(particles.size());
        double max_log = -numeric_limits<double>::infinity();
        for (int i = 0; i < static_cast<int>(particles.size()); ++i) {{
            const Particle& p = particles[i];
            double prob = p.eps * inv_nc;
            if (obs_can_win) {{
                double s[4] = {{
                    cs.max_val[0] > 0 ? cs.max_val[0] * p.wa : -1.0,
                    cs.max_val[1] > 0 ? cs.max_val[1] * p.wb : -1.0,
                    cs.max_val[2] > 0 ? cs.max_val[2] * p.wc : -1.0,
                    cs.max_val[3] > 0 ? cs.max_val[3] * p.wd : -1.0,
                }};
                double best_s = max(max(s[0], s[1]), max(s[2], s[3]));
                if (best_s < 0.0) {{
                    prob += (1.0 - p.eps) / static_cast<double>(max(cs.type_cnt[4], 1));
                }} else if (obs_t < 4) {{
                    double tol = 1e-9 * max(best_s, 1.0);
                    if (s[obs_t] >= best_s - tol) {{
                        int best_cnt = 0;
                        for (int t = 0; t < 4; ++t) {{
                            if (s[t] >= best_s - tol) best_cnt += cs.type_cnt[t];
                        }}
                        prob += (1.0 - p.eps) / static_cast<double>(max(best_cnt, 1));
                    }}
                }}
            }}
            double log_w = log(max(weights[i], 1e-300)) + log(max(prob, 1e-300));
            max_log = max(max_log, log_w);
            logs.push_back(log_w);
        }}

        double sum = 0.0;
        for (int i = 0; i < static_cast<int>(weights.size()); ++i) {{
            weights[i] = exp(logs[i] - max_log);
            sum += weights[i];
        }}
        if (!isfinite(sum) || sum <= 0.0) {{
            fill(weights.begin(), weights.end(), 1.0 / static_cast<double>(weights.size()));
            return;
        }}
        for (double& w : weights) w /= sum;
        if (ess() < 0.5 * static_cast<double>(particles.size())) resample();
    }}

    void resample() {{
        int n = static_cast<int>(particles.size());
        Particle m = mean();
        Particle s = stddev(m);
        vector<double> cumulative(n);
        partial_sum(weights.begin(), weights.end(), cumulative.begin());
        cumulative.back() = 1.0;
        double step = 1.0 / static_cast<double>(n);
        double u = rng.next_f64() * step;
        double a = 0.98;
        double h = sqrt(1.0 - a * a);
        int idx = 0;
        vector<Particle> next;
        next.reserve(n);
        auto jitter = [&](double value, double mean_value, double sd, double low, double high) {{
            double center = a * value + (1.0 - a) * mean_value;
            return min(high, max(low, center + h * sd * rng.normal()));
        }};
        for (int i = 0; i < n; ++i) {{
            while (idx + 1 < n && cumulative[idx] < u) ++idx;
            Particle p = particles[idx];
            next.push_back(Particle{{
                jitter(p.wa, m.wa, s.wa, 0.3, 1.0),
                jitter(p.wb, m.wb, s.wb, 0.3, 1.0),
                jitter(p.wc, m.wc, s.wc, 0.3, 1.0),
                jitter(p.wd, m.wd, s.wd, 0.3, 1.0),
                jitter(p.eps, m.eps, s.eps, 0.1, 0.5),
            }});
            u += step;
        }}
        particles = move(next);
        fill(weights.begin(), weights.end(), 1.0 / static_cast<double>(n));
    }}

    array<float, N * N> predictive_distribution(const State& st, int player, int max_particles = 0) const {{
        array<float, N * N> out{{}};
        vector<pair<int, int>> candidates = get_candidates(st, player);
        if (candidates.empty()) return out;
        CandSummary cs = summarize_candidates(st, player, candidates);
        int n = static_cast<int>(particles.size());
        int stride = (max_particles > 0 && max_particles < n) ? max(1, n / max_particles) : 1;
        double inv_w = 1.0;
        if (stride > 1) {{
            double wsum = 0.0;
            for (int i = 0; i < n; i += stride) wsum += weights[i];
            if (wsum > 0.0) inv_w = 1.0 / wsum;
        }}
        double rand_sum = 0.0;
        double type_prob[5] = {{0.0, 0.0, 0.0, 0.0, 0.0}};
        for (int i = 0; i < n; i += stride) {{
            const Particle& p = particles[i];
            double w = weights[i] * inv_w;
            rand_sum += w * p.eps;
            double s[4] = {{
                cs.max_val[0] > 0 ? cs.max_val[0] * p.wa : -1.0,
                cs.max_val[1] > 0 ? cs.max_val[1] * p.wb : -1.0,
                cs.max_val[2] > 0 ? cs.max_val[2] * p.wc : -1.0,
                cs.max_val[3] > 0 ? cs.max_val[3] * p.wd : -1.0,
            }};
            double best_s = max(max(s[0], s[1]), max(s[2], s[3]));
            if (best_s < 0.0) {{
                type_prob[4] += w * (1.0 - p.eps);
            }} else {{
                double tol = 1e-9 * max(best_s, 1.0);
                int best_cnt = 0;
                for (int t = 0; t < 4; ++t) {{
                    if (s[t] >= best_s - tol) best_cnt += cs.type_cnt[t];
                }}
                double g = w * (1.0 - p.eps) / static_cast<double>(max(best_cnt, 1));
                for (int t = 0; t < 4; ++t) {{
                    if (s[t] >= best_s - tol) type_prob[t] += g;
                }}
            }}
        }}
        double base_rand = rand_sum / static_cast<double>(cs.nc);
        double t4_add = cs.type_cnt[4] > 0 ? type_prob[4] / static_cast<double>(cs.type_cnt[4]) : 0.0;
        for (int i = 0; i < cs.nc; ++i) {{
            auto [x, y] = candidates[i];
            int t = cs.cand_type[i];
            double add = base_rand;
            if (t == 4) add += t4_add;
            else if (cs.cand_val[i] == cs.max_val[t]) add += type_prob[t];
            out[x * N + y] = static_cast<float>(add);
        }}
        return out;
    }}
}};

array<unsigned char, N * N> reach_mask(const State& st, int player) {{
    array<unsigned char, N * N> mask{{}};
    for (auto [x, y] : get_candidates(st, player)) mask[x * N + y] = 1;
    return mask;
}}

array<float, N * N> dist_to_sources(const array<unsigned char, N * N>& sources) {{
    constexpr int INF = 1 << 20;
    array<int, N * N> dist;
    dist.fill(INF);
    bool has_source = false;
    for (int idx = 0; idx < N * N; ++idx) {{
        if (sources[idx]) {{
            dist[idx] = 0;
            has_source = true;
        }}
    }}
    array<float, N * N> out{{}};
    if (!has_source) {{
        out.fill(1.0f);
        return out;
    }}
    for (int x = 0; x < N; ++x) {{
        for (int y = 0; y < N; ++y) {{
            int idx = x * N + y;
            if (x > 0) dist[idx] = min(dist[idx], dist[(x - 1) * N + y] + 1);
            if (y > 0) dist[idx] = min(dist[idx], dist[x * N + y - 1] + 1);
        }}
    }}
    for (int x = N - 1; x >= 0; --x) {{
        for (int y = N - 1; y >= 0; --y) {{
            int idx = x * N + y;
            if (x + 1 < N) dist[idx] = min(dist[idx], dist[(x + 1) * N + y] + 1);
            if (y + 1 < N) dist[idx] = min(dist[idx], dist[x * N + y + 1] + 1);
        }}
    }}
    for (int idx = 0; idx < N * N; ++idx) out[idx] = dist[idx] >= INF ? 1.0f : dist[idx] / 18.0f;
    return out;
}}

pair<torch::Tensor, torch::Tensor> encode(
    const State& st,
    const vector<pair<int, int>>& candidates,
    const vector<ParticleFilterSmc>& pfilters,
    int pf_max_particles = 0,
    bool need_af = true
) {{
    vector<float> planes(NUM_PLANES * N * N, 0.0f);
    auto at = [&](int plane, int x, int y) -> float& {{
        return planes[(plane * N + x) * N + y];
    }};

    float mean_values = 0.0f;
    for (int i = 0; i < N; ++i) {{
        for (int j = 0; j < N; ++j) mean_values += st.values[i][j];
    }}
    mean_values /= static_cast<float>(N * N);
    mean_values = max(mean_values, 1.0f);
    for (int i = 0; i < N; ++i) {{
        for (int j = 0; j < N; ++j) at(0, i, j) = st.values[i][j] / mean_values;
    }}

    auto scores = player_scores(st);
    auto mapped = player_id_map(scores, st.m);

    for (int i = 0; i < N; ++i) {{
        for (int j = 0; j < N; ++j) {{
            int owner = st.owner[i][j];
            int mapped_owner = owner < 0 ? -1 : mapped[owner];
            at(mapped_owner + 2, i, j) = 1.0f;
            int lv = st.level[i][j];
            if (1 <= lv && lv <= MAX_LEVEL) at(9 + lv, i, j) = 1.0f;
        }}
    }}

    for (int p = 0; p < st.m; ++p) {{
        int mp = mapped[p];
        auto [x, y] = st.pos[p];
        if (0 <= mp && mp < MAX_PLAYERS && 0 <= x && x < N && 0 <= y && y < N) {{
            at(15 + mp, x, y) = 1.0f;
        }}
    }}

    for (int i = 0; i < N; ++i) {{
        for (int j = 0; j < N; ++j) {{
            at(23, i, j) = (100.0f - static_cast<float>(st.turn)) / 100.0f;
            at(PLANE_M, i, j) = static_cast<float>(st.m) / MAX_PLAYERS;
            at(PLANE_U, i, j) = static_cast<float>(st.u) / MAX_LEVEL;
        }}
    }}

    float player0_score = scores[0];
    float max_ai_score = 0.0f;
    for (int p = 1; p < st.m; ++p) max_ai_score = max(max_ai_score, scores[p]);
    float total_capacity = 0.0f;
    for (int i = 0; i < N; ++i) {{
        for (int j = 0; j < N; ++j) total_capacity += st.values[i][j] * max(st.u, 1);
    }}
    total_capacity = max(total_capacity, 1.0f);
    for (int i = 0; i < N; ++i) {{
        for (int j = 0; j < N; ++j) {{
            at(PLANE_SCORE_RATIO, i, j) = player0_score / max(max_ai_score, 1.0f);
            at(PLANE_SCORE_DIFF, i, j) = (player0_score - max_ai_score) / total_capacity;
        }}
    }}

    for (auto [x, y] : candidates) at(PLANE_LEGAL_MASK, x, y) = 1.0f;
    for (int p = 0; p < st.m; ++p) {{
        int mp = mapped[p];
        if (0 <= mp && mp < MAX_PLAYERS) {{
            float normalized_score = scores[p] / total_capacity;
            for (int i = 0; i < N; ++i) {{
                for (int j = 0; j < N; ++j) {{
                    at(PLANE_PLAYER_SCORE_START + mp, i, j) = normalized_score;
                }}
            }}
            int param_start = PLANE_ORACLE_PARAM_START + mp * ORACLE_PARAMS_PER_PLAYER;
            Particle params = p > 0 ? pfilters[p - 1].mean() : Particle{{}};
            array<float, ORACLE_PARAMS_PER_PLAYER> values{{
                static_cast<float>(params.wa),
                static_cast<float>(params.wb),
                static_cast<float>(params.wc),
                static_cast<float>(params.wd),
                static_cast<float>(params.eps),
            }};
            for (int k = 0; k < ORACLE_PARAMS_PER_PLAYER; ++k) {{
                for (int i = 0; i < N; ++i) {{
                    for (int j = 0; j < N; ++j) at(param_start + k, i, j) = values[k];
                }}
            }}
        }}
    }}

    vector<array<unsigned char, N * N>> comp_masks;
    vector<array<unsigned char, N * N>> reach_masks;
    vector<array<float, N * N>> next_planes;
    comp_masks.reserve(st.m);
    reach_masks.reserve(st.m);
    next_planes.reserve(st.m);
    for (int p = 0; p < st.m; ++p) {{
        comp_masks.push_back(connected_component_mask(st, p));
        reach_masks.push_back(reach_mask(st, p));
        if (p == 0) {{
            array<float, N * N> own_next{{}};
            for (int idx = 0; idx < N * N; ++idx) {{
                own_next[idx] = reach_masks.back()[idx] ? 1.0f : 0.0f;
            }}
            next_planes.push_back(own_next);
        }} else {{
            next_planes.push_back(pfilters[p - 1].predictive_distribution(st, p, pf_max_particles));
        }}
    }}

    for (int p = 0; p < st.m; ++p) {{
        int mp = mapped[p];
        if (mp < 0 || mp >= MAX_PLAYERS) continue;
        array<unsigned char, N * N> owner_sources{{}};
        for (int i = 0; i < N; ++i) {{
            for (int j = 0; j < N; ++j) owner_sources[i * N + j] = st.owner[i][j] == p;
        }}
        auto dist_owner = dist_to_sources(owner_sources);
        auto dist_comp = dist_to_sources(comp_masks[p]);
        for (int idx = 0; idx < N * N; ++idx) {{
            int i = idx / N;
            int j = idx % N;
            at(PLANE_COMP_START + mp, i, j) = comp_masks[p][idx] ? 1.0f : 0.0f;
            at(PLANE_REACH_START + mp, i, j) = reach_masks[p][idx] ? 1.0f : 0.0f;
            at(PLANE_NEXT_GREEDY_START + mp, i, j) = next_planes[p][idx];
            at(PLANE_DIST_OWNER_START + mp, i, j) = dist_owner[idx];
            at(PLANE_DIST_COMP_START + mp, i, j) = dist_comp[idx];
        }}
    }}

    const float inv_board_span = 1.0f / static_cast<float>(N - 1);
    const float pos0_x_norm = static_cast<float>(st.pos[0].first) * inv_board_span;
    const float pos0_y_norm = static_cast<float>(st.pos[0].second) * inv_board_span;
    for (int i = 0; i < N; ++i) {{
        for (int j = 0; j < N; ++j) {{
            float dx = abs(static_cast<float>(i) - 4.5f);
            float dy = abs(static_cast<float>(j) - 4.5f);
            at(PLANE_DIST_CENTER, i, j) = (dx + dy) / 9.0f;
            at(PLANE_X_NORM, i, j) = static_cast<float>(i) * inv_board_span;
            at(PLANE_Y_NORM, i, j) = static_cast<float>(j) * inv_board_span;
            at(PLANE_POS0_X_NORM, i, j) = pos0_x_norm;
            at(PLANE_POS0_Y_NORM, i, j) = pos0_y_norm;
        }}
    }}

    const float level_capacity = max(static_cast<float>(N * N * max(st.u, 1)), 1.0f);
    for (int p = 0; p < st.m; ++p) {{
        int mp = mapped[p];
        if (mp < 0 || mp >= MAX_PLAYERS) continue;
        float owner_level_sum = 0.0f;
        float owner_level_value_sum = 0.0f;
        float comp_level_sum = 0.0f;
        float comp_level_value_sum = 0.0f;
        for (int i = 0; i < N; ++i) {{
            for (int j = 0; j < N; ++j) {{
                float level = static_cast<float>(st.level[i][j]);
                float level_value = level * static_cast<float>(st.values[i][j]);
                if (st.owner[i][j] == p) {{
                    owner_level_sum += level;
                    owner_level_value_sum += level_value;
                }}
                if (comp_masks[p][i * N + j]) {{
                    comp_level_sum += level;
                    comp_level_value_sum += level_value;
                }}
            }}
        }}
        int agg_start = PLANE_PLAYER_AGG_START + mp * PLAYER_AGG_FEATURES;
        for (int i = 0; i < N; ++i) {{
            for (int j = 0; j < N; ++j) {{
                at(agg_start + PLAYER_AGG_OWNER_LEVEL_SUM, i, j) = owner_level_sum / level_capacity;
                at(agg_start + PLAYER_AGG_OWNER_LEVEL_VALUE_SUM, i, j) =
                    owner_level_value_sum / total_capacity;
                at(agg_start + PLAYER_AGG_COMP_LEVEL_SUM, i, j) = comp_level_sum / level_capacity;
                at(agg_start + PLAYER_AGG_COMP_LEVEL_VALUE_SUM, i, j) =
                    comp_level_value_sum / total_capacity;
            }}
        }}
    }}

    if (!need_af) {{
        return {{
            torch::from_blob(planes.data(), {{1, NUM_PLANES, N, N}}, torch::kFloat32).clone(),
            torch::Tensor(),
        }};
    }}

    vector<float> action_features(ACTION_FEATURE_DIM * N * N, 0.0f);
    auto af_at = [&](int feat, int x, int y) -> float& {{
        return action_features[(feat * N + x) * N + y];
    }};
    int top1_player = 0;
    float second_ai_score = 0.0f;
    for (int p = 1; p < st.m; ++p) {{
        if (mapped[p] == 1) top1_player = p;
        else if (mapped[p] == 2) second_ai_score = scores[p];
    }}
    const float cur_official = log2f(1.0f + player0_score / max(max_ai_score, 1.0f));
    const float inv_u = 1.0f / static_cast<float>(max(st.u, 1));
    const float inv_4mean = 1.0f / (4.0f * mean_values);
    const auto [pos0_x, pos0_y] = st.pos[0];
    for (auto [x, y] : candidates) {{
        const int idx = x * N + y;
        const int owner = st.owner[x][y];
        const int level = st.level[x][y];
        const float value = static_cast<float>(st.values[x][y]);
        float delta_s0_raw = 0.0f;
        float delta_s_enemy_raw = 0.0f;
        float is_expand_empty = 0.0f;
        float is_upgrade_own = 0.0f;
        float is_wasted_move = 0.0f;
        float is_capture_lv1 = 0.0f;
        float is_bounce_attack = 0.0f;
        int next_level = level;
        if (owner == -1) {{
            delta_s0_raw = value;
            is_expand_empty = 1.0f;
            next_level = 1;
        }} else if (owner == 0) {{
            if (level < st.u) {{
                delta_s0_raw = value;
                is_upgrade_own = 1.0f;
                next_level = level + 1;
            }} else {{
                is_wasted_move = 1.0f;
            }}
        }} else if (level == 1) {{
            delta_s0_raw = value;
            delta_s_enemy_raw = value;
            is_capture_lv1 = 1.0f;
            next_level = 1;
        }} else {{
            delta_s_enemy_raw = value;
            is_bounce_attack = 1.0f;
            next_level = level - 1;
        }}
        const bool is_top1_owner = top1_player > 0 && owner == top1_player;
        const float delta_s_top1_raw = is_top1_owner ? delta_s_enemy_raw : 0.0f;
        const float new_max_ai = is_top1_owner
            ? max(max_ai_score - delta_s_top1_raw, second_ai_score)
            : max_ai_score;
        const float new_official =
            log2f(1.0f + (player0_score + delta_s0_raw) / max(new_max_ai, 1.0f));
        const float delta_official = new_official - cur_official;

        float p_none = 1.0f;
        for (int p = 1; p < st.m; ++p) {{
            float prob = min(max(next_planes[p][idx], 0.0f), 1.0f);
            p_none *= (1.0f - prob);
        }}
        const float p_any = 1.0f - p_none;
        const float p_top1 = top1_player > 0 ? next_planes[top1_player][idx] : 0.0f;
        const float p_collision_fail = owner != 0 ? p_any : 0.0f;
        const float p_defend_own = owner == 0 ? p_any : 0.0f;

        const float dist_pos0 =
            static_cast<float>(abs(x - pos0_x) + abs(y - pos0_y)) / 18.0f;
        float adj_unowned_val = 0.0f;
        float adj_own_cnt = 0.0f;
        constexpr int dx[4] = {{-1, 1, 0, 0}};
        constexpr int dy[4] = {{0, 0, -1, 1}};
        for (int d = 0; d < 4; ++d) {{
            int nx = x + dx[d];
            int ny = y + dy[d];
            if (0 <= nx && nx < N && 0 <= ny && ny < N) {{
                if (st.owner[nx][ny] == 0) adj_own_cnt += 1.0f;
                else adj_unowned_val += static_cast<float>(st.values[nx][ny]);
            }}
        }}
        const float feats[ACTION_FEATURE_DIM] = {{
            delta_official,
            delta_s0_raw / total_capacity,
            delta_s_top1_raw / total_capacity,
            delta_s_enemy_raw / total_capacity,
            is_expand_empty,
            is_upgrade_own,
            is_wasted_move,
            is_capture_lv1,
            is_bounce_attack,
            static_cast<float>(next_level) * inv_u,
            p_any,
            p_top1,
            p_collision_fail,
            p_defend_own,
            dist_pos0,
            adj_unowned_val * inv_4mean,
            adj_own_cnt * 0.25f,
        }};
        for (int f = 0; f < ACTION_FEATURE_DIM; ++f) af_at(f, x, y) = feats[f];
    }}

    return {{
        torch::from_blob(planes.data(), {{1, NUM_PLANES, N, N}}, torch::kFloat32)
            .to(torch::kBFloat16),
        torch::from_blob(action_features.data(), {{1, ACTION_FEATURE_DIM, N, N}}, torch::kFloat32)
            .to(torch::kBFloat16),
    }};
}}

torch::jit::script::Module load_model() {{
    vector<unsigned char> model_bytes = decode_base91(kEncodedModel);
    string model_data(reinterpret_cast<const char*>(model_bytes.data()), model_bytes.size());
    istringstream input(model_data, ios::binary);
    torch::NoGradGuard no_grad;
    auto module = torch::jit::load(input, torch::kCPU);
    module.eval();
    return module;
}}

pair<int, int> choose_action(
    torch::jit::script::Module& module,
    const State& st,
    const vector<ParticleFilterSmc>& pfilters,
    mt19937& rng
) {{
    vector<pair<int, int>> candidates = get_candidates(st, 0);
    if (candidates.empty()) return st.pos[0];
    torch::NoGradGuard no_grad;
    auto [input, action_features] = encode(st, candidates, pfilters);
    auto output = module.forward({{input, action_features}}).toTuple();
    torch::Tensor logits = output->elements()[0].toTensor()
        .to(torch::kFloat32)
        .reshape({{N * N}})
        .contiguous();
    auto acc = logits.accessor<float, 1>();

    if (ACTION_TEMPERATURE <= 0.0) {{
        pair<int, int> best = candidates[0];
        float best_logit = -numeric_limits<float>::infinity();
        for (auto [x, y] : candidates) {{
            int idx = x * N + y;
            if (acc[idx] > best_logit) {{
                best_logit = acc[idx];
                best = {{x, y}};
            }}
        }}
        return best;
    }}

    float max_logit = -numeric_limits<float>::infinity();
    for (auto [x, y] : candidates) {{
        int idx = x * N + y;
        max_logit = max(max_logit, acc[idx]);
    }}
    vector<double> weights;
    weights.reserve(candidates.size());
    for (auto [x, y] : candidates) {{
        int idx = x * N + y;
        weights.push_back(exp(static_cast<double>(acc[idx] - max_logit) / ACTION_TEMPERATURE));
    }}
    discrete_distribution<int> dist(weights.begin(), weights.end());
    return candidates[dist(rng)];
}}

}}  // namespace

int main() {{
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    at::set_num_threads(1);
    at::set_num_interop_threads(1);

    State st;
    int input_n = 0;
    cin >> input_n >> st.m >> st.turn >> st.u;
    st.turn = 0;
    for (int i = 0; i < N; ++i) {{
        for (int j = 0; j < N; ++j) cin >> st.values[i][j];
    }}
    for (int p = 0; p < st.m; ++p) {{
        cin >> st.pos[p].first >> st.pos[p].second;
    }}
    for (int i = 0; i < N; ++i) {{
        for (int j = 0; j < N; ++j) {{
            st.owner[i][j] = -1;
            st.level[i][j] = 0;
        }}
    }}
    for (int p = 0; p < st.m; ++p) {{
        auto [x, y] = st.pos[p];
        st.owner[x][y] = p;
        st.level[x][y] = 1;
    }}

    auto module = load_model();
    vector<ParticleFilterSmc> pfilters;
    pfilters.reserve(max(st.m - 1, 0));
    for (int p = 1; p < st.m; ++p) {{
        pfilters.emplace_back(
            PF_PARTICLES,
            0xa0761d6478bd642fULL ^ (static_cast<uint64_t>(p) << 32)
        );
    }}
    mt19937 rng(static_cast<uint32_t>(
        chrono::steady_clock::now().time_since_epoch().count()
    ));

    for (int t = 0; t < T; ++t) {{
        st.turn = t;
        auto [x, y] = choose_action(module, st, pfilters, rng);
        cout << x << ' ' << y << endl;

        vector<pair<int, int>> selected(st.m);
        for (int p = 0; p < st.m; ++p) {{
            int tx, ty;
            cin >> tx >> ty;
            selected[p] = {{tx, ty}};
        }}
        for (int p = 1; p < st.m; ++p) {{
            pfilters[p - 1].update(st, p, selected[p]);
        }}
        for (int p = 0; p < st.m; ++p) {{
            cin >> st.pos[p].first >> st.pos[p].second;
        }}
        for (int i = 0; i < N; ++i) {{
            for (int j = 0; j < N; ++j) cin >> st.owner[i][j];
        }}
        for (int i = 0; i < N; ++i) {{
            for (int j = 0; j < N; ++j) cin >> st.level[i][j];
        }}
    }}
    return 0;
}}
"""


def render_q4_cpp(
    encoded_model: str,
    *,
    checkpoint_name: str,
    packed_size: int,
    pf_particles: int,
    temperature: float,
    channels: int,
    blocks: int,
    kernel_size: int = 3,
    global_context: bool = False,
    grid_attention: bool = False,
    tta_folds: int = 1,
) -> str:
    """Render an actor-only, direct LibTorch q4 inference submission."""
    if channels <= 0 or blocks <= 0:
        raise ValueError("q4 export requires positive model channels and blocks")
    groups = next(groups for groups in range(min(8, channels), 0, -1) if channels % groups == 0)
    source = render_cpp(
        encoded_model,
        checkpoint_name=checkpoint_name,
        torchscript_size=packed_size,
        pf_particles=pf_particles,
        temperature=temperature,
    )
    direct_model = r"""
using torch::Tensor;

constexpr int MODEL_CHANNELS = __MODEL_CHANNELS__;
constexpr int MODEL_BLOCKS = __MODEL_BLOCKS__;
constexpr int MODEL_GROUPS = __MODEL_GROUPS__;
constexpr int MODEL_KERNEL_SIZE = __MODEL_KERNEL_SIZE__;
constexpr bool MODEL_GLOBAL_CONTEXT = __MODEL_GLOBAL_CONTEXT__;
constexpr bool MODEL_GRID_ATTENTION = __MODEL_GRID_ATTENTION__;
constexpr int TYPED_NUM_PLANES = NUM_PLANES + 2;
constexpr double RESIDUAL_BRANCH_SCALE = 1.0 / (MODEL_BLOCKS + (MODEL_GRID_ATTENTION ? 1 : 0));

Tensor conv2d(
    const Tensor& input,
    const Tensor& weight,
    const Tensor& bias,
    int64_t groups,
    int64_t padding
) {
    namespace F = torch::nn::functional;
    return F::conv2d(
        input,
        weight,
        F::Conv2dFuncOptions().bias(bias).groups(groups).padding(padding)
    );
}

Tensor qlinear(const Tensor& x, const Tensor& weight, const Tensor& bias = Tensor()) {
    return torch::nn::functional::linear(x, weight, bias);
}

Tensor layer_norm(const Tensor& input, const Tensor& weight, const Tensor& bias) {
    return torch::layer_norm(input, {input.size(-1)}, weight, bias, 1e-5);
}

Tensor group_norm(const Tensor& input, const Tensor& weight, const Tensor& bias, int64_t groups, int64_t channels) {
    (void)channels;
    return torch::group_norm(input, groups, weight, bias, 1e-5);
}

struct ConvNeXtBlock {
    int channels = MODEL_CHANNELS;
    int kernel_size = MODEL_KERNEL_SIZE;
    bool global_context = MODEL_GLOBAL_CONTEXT;
    double residual_branch_scale = RESIDUAL_BRANCH_SCALE;
    Tensor layer_scale;
    Tensor depthwise_weight, depthwise_bias;
    Tensor norm_weight, norm_bias;
    Tensor pointwise1_weight, pointwise1_bias;
    Tensor pointwise2_weight, pointwise2_bias;
    Tensor gc1_weight, gc1_bias;
    Tensor gc2_weight, gc2_bias;

    Tensor forward(const Tensor& input) const {
        Tensor residual = input;
        Tensor y = conv2d(input, depthwise_weight, depthwise_bias, channels, kernel_size / 2);
        Tensor gate;
        if (global_context) {
            Tensor gc = torch::cat({y.mean({2, 3}), y.amax({2, 3})}, 1);
            gc = torch::gelu(qlinear(gc, gc1_weight, gc1_bias));
            gate = torch::sigmoid(qlinear(gc, gc2_weight, gc2_bias));
        }
        y = y.permute({0, 2, 3, 1}).contiguous();
        y = torch::layer_norm(y, {channels}, norm_weight, norm_bias, 1e-5);
        y = qlinear(y, pointwise1_weight, pointwise1_bias);
        y = torch::gelu(y);
        y = qlinear(y, pointwise2_weight, pointwise2_bias);
        if (global_context) {
            y = y * gate.unsqueeze(1).unsqueeze(1);
        }
        y = y * layer_scale;
        y = y.permute({0, 3, 1, 2});
        return (1.0 - residual_branch_scale) * residual
            + residual_branch_scale * y;
    }
};

struct GridAttentionBlock {
    int channels = MODEL_CHANNELS;
    int num_heads = 4;
    double residual_branch_scale = RESIDUAL_BRANCH_SCALE;
    Tensor norm_weight, norm_bias;
    Tensor qkv_weight, qkv_bias;
    Tensor proj_weight, proj_bias;
    Tensor layer_scale;
    Tensor forward(const Tensor& x) const {
        const int64_t b = x.size(0);
        const int64_t hdim = channels / num_heads;
        Tensor tokens = x.flatten(2).transpose(1, 2).contiguous();
        Tensor h = torch::layer_norm(tokens, {channels}, norm_weight, norm_bias, 1e-5);
        Tensor qkv = qlinear(h, qkv_weight, qkv_bias)
            .reshape({b, N * N, 3, num_heads, hdim})
            .permute({2, 0, 3, 1, 4});
        Tensor attn = at::scaled_dot_product_attention(qkv.select(0, 0), qkv.select(0, 1), qkv.select(0, 2));
        Tensor out = attn.transpose(1, 2).contiguous().reshape({b, N * N, channels});
        out = qlinear(out, proj_weight, proj_bias) * layer_scale;
        Tensor y = out.transpose(1, 2).reshape({b, channels, N, N});
        return (1.0 - residual_branch_scale) * x + residual_branch_scale * y;
    }
};

struct Q4Reader {
    const vector<unsigned char>& data;
    size_t pos = 0;
    explicit Q4Reader(const vector<unsigned char>& source, int blocks_count = MODEL_BLOCKS, bool has_gc = MODEL_GLOBAL_CONTEXT, bool has_ga = MODEL_GRID_ATTENTION) : data(source) {
        const char magic[] = "AHC061Q4";
        for (int i = 0; i < 8; ++i) {
            if (data.at(pos++) != magic[i]) throw runtime_error("bad q4 model");
        }
        if (data.at(pos++) != 4) throw runtime_error("unsupported q4 model");
        const uint16_t tensor_count =
            uint16_t(data.at(pos)) | (uint16_t(data.at(pos + 1)) << 8);
        pos += 2;
        constexpr uint16_t expected_tensor_count = 26 + 9 * MODEL_BLOCKS;
        const uint16_t active_expected = static_cast<uint16_t>(
            (has_gc ? (26 + 13 * blocks_count) : (26 + 9 * blocks_count)) + (has_ga ? 7 : 0)
        );
        (void)expected_tensor_count;
        if (tensor_count != active_expected) {
            throw runtime_error(
                "q4 tensor count mismatch: got " + to_string(tensor_count)
                + " expected " + to_string(active_expected)
            );
        }
    }
    uint32_t u32() {
        uint32_t value = 0;
        for (int i = 0; i < 4; ++i) value |= uint32_t(data.at(pos++)) << (8 * i);
        return value;
    }
    float half() {
        uint16_t bits = uint16_t(data.at(pos)) | (uint16_t(data.at(pos + 1)) << 8);
        pos += 2;
        c10::Half value;
        memcpy(&value, &bits, sizeof(bits));
        return static_cast<float>(value);
    }
    float f32() {
        uint32_t bits = u32();
        float value;
        memcpy(&value, &bits, sizeof(bits));
        return value;
    }
    Tensor take(vector<int64_t> shape) {
        const int mode = data.at(pos++);
        const uint32_t n = u32();
        int64_t expected = 1;
        for (int64_t d : shape) expected *= d;
        if (n != expected) {
            throw runtime_error(
                "q4 tensor shape mismatch: got " + to_string(n) + " expected " + to_string(expected)
            );
        }
        vector<float> values(n);
        if (mode == 1) {
            for (uint32_t i = 0; i < n; ++i) values[i] = half();
        } else if (mode == 2) {
            const uint32_t groups = (n + 127) / 128;
            const size_t code_start = pos;
            pos += n;
            vector<float> scales(groups);
            for (uint32_t g = 0; g < groups; ++g) scales[g] = f32();
            for (uint32_t i = 0; i < n; ++i) {
                int q = static_cast<int8_t>(data.at(code_start + i));
                values[i] = static_cast<float>(q) * scales[i / 128];
            }
        } else if (mode == 0) {
            const size_t codes = (n + 1) / 2;
            const size_t scales = (n + 127) / 128;
            const size_t code_start = pos;
            pos += codes;
            vector<float> group_scales(scales);
            for (size_t i = 0; i < scales; ++i) group_scales[i] = half();
            for (uint32_t i = 0; i < n; ++i) {
                int q = (data[code_start + i / 2] >> (4 * (i & 1))) & 15;
                if (q >= 8) q -= 16;
                values[i] = q * group_scales[i / 128];
            }
        } else throw runtime_error("bad q4 tensor mode");
        return torch::from_blob(values.data(), shape, torch::kFloat32).clone();
    }
};

struct Q4Policy {
    int channels = MODEL_CHANNELS;
    int num_blocks = MODEL_BLOCKS;
    int groups = MODEL_GROUPS;
    int kernel_size = MODEL_KERNEL_SIZE;
    bool global_context = MODEL_GLOBAL_CONTEXT;
    bool grid_attention = MODEL_GRID_ATTENTION;
    Tensor owner_embedding, level_embedding, position_embedding;
    Tensor cell_encoder1_weight, cell_encoder1_bias;
    Tensor cell_encoder2_weight, cell_encoder2_bias;
    Tensor trunk_weight, trunk_norm_weight, trunk_norm_bias;
    vector<ConvNeXtBlock> blocks;
    GridAttentionBlock grid_attn;
    Tensor query_mlp1_weight, query_mlp1_bias;
    Tensor query_mlp2_weight, query_mlp2_bias;
    Tensor query_norm_weight, query_norm_bias;
    Tensor key_mlp1_weight, key_mlp1_bias;
    Tensor key_mlp2_weight, key_mlp2_bias;
    Tensor rel_proj_weight, rel_proj_bias;
    Tensor key_norm_weight, key_norm_bias;
    Tensor readout_weight, readout_gain;
    Tensor mean, invstd;
    explicit Q4Policy(
        const vector<unsigned char>& bytes,
        int ch = MODEL_CHANNELS,
        int blk = MODEL_BLOCKS,
        int ks = MODEL_KERNEL_SIZE,
        bool gc = MODEL_GLOBAL_CONTEXT,
        bool ga = MODEL_GRID_ATTENTION
    ) : channels(ch), num_blocks(blk), kernel_size(ks), global_context(gc), grid_attention(ga) {
        groups = 1;
        for (int g = min(8, ch); g >= 1; --g) {
            if (ch % g == 0) { groups = g; break; }
        }
        Q4Reader reader(bytes, num_blocks, global_context, grid_attention);
        owner_embedding = reader.take({9, 9});
        level_embedding = reader.take({6, 6});
        position_embedding = reader.take({9, 9});
        if (channels == MODEL_CHANNELS) {
            cell_encoder1_weight = reader.take({MODEL_CHANNELS * 4, TYPED_NUM_PLANES});
        } else {
            cell_encoder1_weight = reader.take({channels * 4, TYPED_NUM_PLANES});
        }
        cell_encoder1_bias = reader.take({channels * 4});
        cell_encoder2_weight = reader.take({channels, channels * 4});
        cell_encoder2_bias = reader.take({channels});
        trunk_weight = reader.take({channels, channels, 3, 3});
        trunk_norm_weight = reader.take({channels});
        trunk_norm_bias = reader.take({channels});
        const int gc_hidden = max(16, channels / 2);
        const double branch_scale = 1.0 / static_cast<double>(num_blocks + (grid_attention ? 1 : 0));
        for (int i = 0; i < num_blocks; ++i) {
            ConvNeXtBlock block;
            block.channels = channels;
            block.kernel_size = kernel_size;
            block.global_context = global_context;
            block.residual_branch_scale = branch_scale;
            block.layer_scale = reader.take({channels});
            block.depthwise_weight = reader.take({channels, 1, kernel_size, kernel_size});
            block.depthwise_bias = reader.take({channels});
            block.norm_weight = reader.take({channels});
            block.norm_bias = reader.take({channels});
            block.pointwise1_weight = reader.take({channels * 4, channels});
            block.pointwise1_bias = reader.take({channels * 4});
            block.pointwise2_weight = reader.take({channels, channels * 4});
            block.pointwise2_bias = reader.take({channels});
            if (global_context) {
                block.gc1_weight = reader.take({gc_hidden, channels * 2});
                block.gc1_bias = reader.take({gc_hidden});
                block.gc2_weight = reader.take({channels, gc_hidden});
                block.gc2_bias = reader.take({channels});
            }
            blocks.push_back(move(block));
        }
        if (grid_attention) {
            grid_attn.channels = channels;
            grid_attn.residual_branch_scale = branch_scale;
            grid_attn.norm_weight = reader.take({channels});
            grid_attn.norm_bias = reader.take({channels});
            grid_attn.qkv_weight = reader.take({channels * 3, channels});
            grid_attn.qkv_bias = reader.take({channels * 3});
            grid_attn.proj_weight = reader.take({channels, channels});
            grid_attn.proj_bias = reader.take({channels});
            grid_attn.layer_scale = reader.take({channels});
        }
        query_mlp1_weight = reader.take({channels * 2, channels * 3});
        query_mlp1_bias = reader.take({channels * 2});
        query_mlp2_weight = reader.take({channels, channels * 2});
        query_mlp2_bias = reader.take({channels});
        query_norm_weight = reader.take({channels});
        query_norm_bias = reader.take({channels});
        key_mlp1_weight = reader.take({channels, channels + ACTION_FEATURE_DIM});
        key_mlp1_bias = reader.take({channels});
        key_mlp2_weight = reader.take({channels, channels});
        key_mlp2_bias = reader.take({channels});
        rel_proj_weight = reader.take({channels, channels});
        rel_proj_bias = reader.take({channels});
        key_norm_weight = reader.take({channels});
        key_norm_bias = reader.take({channels});
        readout_weight = reader.take({1, channels});
        readout_gain = reader.take({1});
        mean = reader.take({1, NUM_PLANES, 1, 1});
        invstd = reader.take({1, NUM_PLANES, 1, 1});
        if (reader.pos != bytes.size()) throw runtime_error("q4 model has trailing data");
    }
    Tensor forward(const Tensor& input, const Tensor& action_features_in) const {
        Tensor raw = input.to(torch::kFloat32);
        Tensor af = action_features_in.to(torch::kFloat32);
        Tensor x_norm = (raw - mean) * invstd;
        Tensor owner = x_norm.slice(1, 1, 10).permute({0, 2, 3, 1});
        Tensor level_source = x_norm.slice(1, 10, 15);
        Tensor level_zero = 1.0 - level_source.sum(1, true);
        Tensor level = torch::cat({level_zero, level_source}, 1)
            .permute({0, 2, 3, 1});
        Tensor position_source = x_norm.slice(1, 15, 23);
        Tensor position_zero = 1.0 - position_source.sum(1, true);
        Tensor position = torch::cat({position_zero, position_source}, 1)
            .permute({0, 2, 3, 1});
        owner = torch::matmul(owner, owner_embedding).permute({0, 3, 1, 2});
        level = torch::matmul(level, level_embedding).permute({0, 3, 1, 2});
        position = torch::matmul(position, position_embedding).permute({0, 3, 1, 2});
        Tensor x = torch::cat(
            {x_norm.slice(1, 0, 1), owner, level, position, x_norm.slice(1, 23)}, 1
        );
        x = x.permute({0, 2, 3, 1});
        x = torch::gelu(qlinear(x, cell_encoder1_weight, cell_encoder1_bias));
        x = qlinear(x, cell_encoder2_weight, cell_encoder2_bias);
        x = x.permute({0, 3, 1, 2});
        x = group_norm(conv2d(x, trunk_weight, Tensor(), 1, 1), trunk_norm_weight, trunk_norm_bias, groups, channels);
        x = torch::relu(x);
        for (const auto& block : blocks) x = block.forward(x);
        if (grid_attention) x = grid_attn.forward(x);

        Tensor avg_h = x.mean({2, 3});
        Tensor max_h = x.amax({2, 3});
        Tensor pos0_mask = x_norm.slice(1, 15, 16);
        Tensor pos0_h = (x * pos0_mask).sum({2, 3});
        Tensor global_ctx = torch::cat({avg_h, max_h, pos0_h}, 1);
        Tensor q = torch::gelu(qlinear(global_ctx, query_mlp1_weight, query_mlp1_bias));
        q = layer_norm(
            qlinear(q, query_mlp2_weight, query_mlp2_bias),
            query_norm_weight,
            query_norm_bias
        );

        Tensor action_in = torch::cat({x, af}, 1).permute({0, 2, 3, 1});
        Tensor k = torch::gelu(qlinear(action_in, key_mlp1_weight, key_mlp1_bias));
        k = qlinear(k, key_mlp2_weight, key_mlp2_bias);
        Tensor legal = af.slice(1, 4, 9).sum(1).clamp(0.0, 1.0).unsqueeze(-1);
        Tensor legal_count = legal.sum({1, 2}, true).clamp_min(1.0);
        Tensor legal_mean = (k * legal).sum({1, 2}, true) / legal_count;
        k = layer_norm(
            k + qlinear(k - legal_mean, rel_proj_weight, rel_proj_bias),
            key_norm_weight,
            key_norm_bias
        );

        Tensor dot_logits = (k * q.unsqueeze(1).unsqueeze(1)).sum(-1)
            / std::sqrt(static_cast<double>(channels));
        Tensor res_logits = (qlinear(k, readout_weight) * readout_gain).squeeze(-1);
        return (dot_logits + res_logits).reshape({input.size(0), N * N});
    }
};

struct Q4Ensemble {
    vector<Q4Policy> models;
    vector<float> weights;
    explicit Q4Ensemble(const vector<unsigned char>& bytes) {
        if (bytes.size() >= 9 && bytes[8] == 6) {
            size_t pos = 9;
            auto u16 = [&]() {
                uint16_t v = uint16_t(bytes.at(pos)) | (uint16_t(bytes.at(pos + 1)) << 8);
                pos += 2;
                return v;
            };
            auto u32 = [&]() {
                uint32_t v = 0;
                for (int i = 0; i < 4; ++i) v |= uint32_t(bytes.at(pos++)) << (8 * i);
                return v;
            };
            uint16_t count = u16();
            models.reserve(count);
            weights.reserve(count);
            for (uint16_t i = 0; i < count; ++i) {
                int ch = static_cast<int>(u16());
                int blk = static_cast<int>(u16());
                int ks = static_cast<int>(bytes.at(pos++));
                bool gc = bytes.at(pos++) != 0;
                bool ga = bytes.at(pos++) != 0;
                uint32_t wbits = u32();
                float w = 1.0f;
                memcpy(&w, &wbits, sizeof(w));
                uint32_t plen = u32();
                vector<unsigned char> sub(bytes.begin() + pos, bytes.begin() + pos + plen);
                pos += plen;
                models.emplace_back(sub, ch, blk, ks, gc, ga);
                weights.push_back(w);
            }
            if (pos != bytes.size()) throw runtime_error("q4 ensemble has trailing data");
        } else {
            models.emplace_back(bytes);
            weights.push_back(1.0f);
        }
    }
    Tensor forward(const Tensor& input, const Tensor& action_features_in) const {
        if (models.size() == 1) {
            return models[0].forward(input, action_features_in);
        }
        Tensor legal_mask = action_features_in.to(torch::kFloat32).slice(1, 4, 9).sum(1)
            .reshape({input.size(0), N * N}) > 0.5f;
        Tensor acc = torch::zeros({input.size(0), N * N}, torch::kFloat32);
        for (size_t i = 0; i < models.size(); ++i) {
            Tensor logits = models[i].forward(input, action_features_in);
            logits = logits.masked_fill(~legal_mask, -1e9f);
            Tensor lp = torch::log_softmax(logits, -1);
            acc = acc + weights[i] * lp;
        }
        return acc;
    }
};
"""
    source = source.replace("\nstruct State {", "\n" + direct_model + "\nstruct State {")
    source = source.replace("__MODEL_CHANNELS__", str(channels))
    source = source.replace("__MODEL_BLOCKS__", str(blocks))
    source = source.replace("__MODEL_GROUPS__", str(groups))
    source = source.replace("__MODEL_KERNEL_SIZE__", str(kernel_size))
    source = source.replace("__MODEL_GLOBAL_CONTEXT__", "true" if global_context else "false")
    source = source.replace("__MODEL_GRID_ATTENTION__", "true" if grid_attention else "false")
    source = source.replace(
        "torch::jit::script::Module load_model() {\n"
        "    vector<unsigned char> model_bytes = decode_base91(kEncodedModel);\n"
        "    string model_data(reinterpret_cast<const char*>(model_bytes.data()), "
        "model_bytes.size());\n"
        "    istringstream input(model_data, ios::binary);\n"
        "    torch::NoGradGuard no_grad;\n"
        "    auto module = torch::jit::load(input, torch::kCPU);\n"
        "    module.eval();\n"
        "    return module;\n"
        "}",
        "Q4Ensemble load_model() { return Q4Ensemble(decode_base91(kEncodedModel)); }",
    )
    source = source.replace("torch::jit::script::Module& module,", "Q4Ensemble& module,")
    source = source.replace(
        "auto output = module.forward({input, action_features}).toTuple();\n"
        "    torch::Tensor logits = output->elements()[0].toTensor()\n"
        "        .to(torch::kFloat32)\n"
        "        .reshape({N * N})\n"
        "        .contiguous();",
        "torch::Tensor logits = module.forward(input, action_features)"
        ".reshape({N * N}).contiguous();",
    )
    # Also add TTA helper when tta_folds > 1
    if tta_folds > 1:
        tta_block = f"""
constexpr int TTA_FOLDS = {tta_folds};

Tensor apply_d4(const Tensor& t, int k) {{
    Tensor out = t;
    if (k >= 4) out = out.flip({{-1}});
    int rot = k % 4;
    if (rot > 0) out = torch::rot90(out, rot, {{-2, -1}});
    return out;
}}

Tensor invert_d4(const Tensor& t, int k) {{
    Tensor out = t;
    int rot = k % 4;
    if (rot > 0) out = torch::rot90(out, 4 - rot, {{-2, -1}});
    if (k >= 4) out = out.flip({{-1}});
    return out;
}}

pair<int, int> transform_pos_d4(int x, int y, int k) {{
    if (k >= 4) y = (N - 1) - y;
    int rot = k % 4;
    for (int r = 0; r < rot; ++r) {{
        int nx = (N - 1) - y;
        int ny = x;
        x = nx;
        y = ny;
    }}
    return {{x, y}};
}}

Tensor forward_tta(
    Q4Ensemble& module,
    const Tensor& input,
    const Tensor& action_features,
    pair<int, int> pos0
) {{
    // 4-fold uses rotations 0,1,2,3; 8-fold uses all D4 symmetries 0..7.
    vector<Tensor> inputs;
    vector<Tensor> afs;
    inputs.reserve(TTA_FOLDS);
    afs.reserve(TTA_FOLDS);
    Tensor orig_xy = input.slice(1, PLANE_X_NORM, PLANE_Y_NORM + 1);
    const float inv_span = 1.0f / static_cast<float>(N - 1);
    for (int k = 0; k < TTA_FOLDS; ++k) {{
        Tensor ti = apply_d4(input, k).clone();
        ti.slice(1, PLANE_X_NORM, PLANE_Y_NORM + 1).copy_(orig_xy);
        auto [tx, ty] = transform_pos_d4(pos0.first, pos0.second, k);
        ti.slice(1, PLANE_POS0_X_NORM, PLANE_POS0_X_NORM + 1).fill_(tx * inv_span);
        ti.slice(1, PLANE_POS0_Y_NORM, PLANE_POS0_Y_NORM + 1).fill_(ty * inv_span);
        inputs.push_back(move(ti));
        afs.push_back(apply_d4(action_features, k));
    }}
    Tensor batch_logits = module.forward(torch::cat(inputs, 0), torch::cat(afs, 0))
        .reshape({{TTA_FOLDS, N, N}});
    Tensor acc_logits = torch::zeros({{N, N}}, torch::kFloat32);
    for (int k = 0; k < TTA_FOLDS; ++k) {{
        acc_logits = acc_logits + invert_d4(batch_logits[k], k);
    }}
    return (acc_logits / static_cast<float>(TTA_FOLDS)).reshape({{N * N}}).contiguous();
}}
"""
        source = source.replace(
            "pair<int, int> choose_action(",
            tta_block + "\npair<int, int> choose_action(",
            1,
        )
        source = source.replace(
            "torch::Tensor logits = module.forward(input, action_features)"
            ".reshape({N * N}).contiguous();",
            "torch::Tensor logits = forward_tta(module, input, action_features, st.pos[0]);",
            1,
        )
    source = source.replace("auto module = load_model();", "Q4Ensemble module = load_model();")
    return source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pf-particles", type=int)
    parser.add_argument(
        "--quantized-q4",
        action="store_true",
        help="emit an actor-only 4-bit grouped-quantized submission",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Softmax sampling temperature. Use <= 0 for greedy argmax.",
    )
    parser.add_argument(
        "--tta-folds",
        type=int,
        default=1,
        choices=(1, 4, 8),
        help="Number of D4 test-time augmentation folds (1, 4, or 8).",
    )
    parser.add_argument(
        "--extra-model",
        action="append",
        default=[],
        help="Additional ensemble model as run_dir:checkpoint_path[:weight] (repeatable).",
    )
    parser.add_argument(
        "--primary-weight",
        type=float,
        default=1.0,
        help="Ensemble weight for the primary model.",
    )
    args = parser.parse_args()

    run_dir = args.run_dir
    config = json.loads((run_dir / "config.json").read_text())
    checkpoint = args.checkpoint or (run_dir / "checkpoint_latest.pt")
    output = args.output or (run_dir / "submit.cpp")

    if args.quantized_q4:
        if args.extra_model:
            entries: list[tuple[Path, dict[str, object], float]] = [
                (checkpoint, config, float(args.primary_weight))
            ]
            for spec in args.extra_model:
                parts = spec.split(":")
                if len(parts) < 2 or len(parts) > 3:
                    raise ValueError(f"invalid --extra-model spec: {spec}")
                e_run_dir = Path(parts[0])
                e_ckpt = Path(parts[1])
                e_weight = float(parts[2]) if len(parts) == 3 else 1.0
                e_cfg = json.loads((e_run_dir / "config.json").read_text())
                entries.append((e_ckpt, e_cfg, e_weight))
            packed = pack_q4_ensemble(entries)
            ckpt_label = f"ens{len(entries)}"
        else:
            packed = pack_q4_policy(checkpoint, config)
            ckpt_label = checkpoint.stem.replace("step_", "s").replace(
                "checkpoint_latest",
                "latest",
            )
        encoded = base91_encode(packed)
        rendered = render_q4_cpp(
            encoded,
            checkpoint_name=ckpt_label,
            packed_size=len(packed),
            pf_particles=int(args.pf_particles or config.get("pf_particles", 16)),
            temperature=args.temperature,
            channels=int(cast(Any, config["model_channels"])),
            blocks=int(cast(Any, config["model_blocks"])),
            kernel_size=int(cast(Any, config.get("model_kernel_size", 3))),
            global_context=bool(config.get("model_global_context", False)),
            grid_attention=bool(config.get("model_grid_attention", False)),
            tta_folds=args.tta_folds,
        )
        print(f"q4_packed_bytes={len(packed)}")
    else:
        torchscript = export_torchscript(checkpoint, config)
        encoded = base91_encode(torchscript)
        rendered = render_cpp(
            encoded,
            checkpoint_name=checkpoint.stem.replace("step_", "s").replace(
                "checkpoint_latest",
                "latest",
            ),
            torchscript_size=len(torchscript),
            pf_particles=int(args.pf_particles or config.get("pf_particles", 16)),
            temperature=args.temperature,
        )
        print(f"torchscript_bytes={len(torchscript)}")
    output.write_text(rendered)
    print(f"checkpoint={checkpoint}")
    print(f"base91_chars={len(encoded)}")
    print(f"output={output}")


if __name__ == "__main__":
    main()
