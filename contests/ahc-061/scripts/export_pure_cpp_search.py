# ruff: noqa: E501
"""Export AHC061 Q4/Q8 Policy+Value Expectimax submission in pure C++20 (zero LibTorch)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_q4_search import pack_q4_policy_value  # noqa: E402
from export_torchscript_submit import base91_encode, c_string_literal_chunks  # noqa: E402


def _compact_cpp(source: str) -> str:
    """Strip leading indentation and blank lines outside the embedded model literal."""
    out: list[str] = []
    for line in source.splitlines():
        if line.startswith('R"Q'):
            out.append(line)
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        out.append(stripped)
    return "\n".join(out) + "\n"


def render_pure_cpp_search(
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
    reserve_ms_per_turn: float = 2.7,
    min_ms_per_turn_1step: float = 1.5,
    min_ms_per_turn_throttle: float = 3.75,
    min_ms_per_turn_2step: float = 2.7,
) -> str:
    v_channels = (
        channels if critic_channels is None or critic_channels <= 0 else int(critic_channels)
    )
    resolved_mu_mode = (
        adaptive_mu_mode if adaptive_mu_mode is not None else ("both" if adaptive_mu else "off")
    )
    if resolved_mu_mode not in {"off", "both", "m6_only", "u1m4_only"}:
        raise ValueError(f"unsupported adaptive_mu_mode: {resolved_mu_mode!r}")
    mu_enable_m6 = resolved_mu_mode in {"both", "m6_only"}
    mu_enable_u1m4 = resolved_mu_mode in {"both", "u1m4_only"}

    encoded_chunks = c_string_literal_chunks(encoded)
    groups = 1
    for g in range(min(8, channels), 0, -1):
        if channels % g == 0:
            groups = g
            break
    v_groups = 1
    for g in range(min(8, v_channels), 0, -1):
        if v_channels % g == 0:
            v_groups = g
            break

    return _compact_cpp(f"""// Pure C++20 AHC061 Q4/Q8 Expectimax submission (zero LibTorch)
// checkpoint={checkpoint_name} packed_bytes={packed_size}
#if defined(__x86_64__) && !defined(__APPLE__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3")
#pragma GCC target("avx2,fma")
#define AHC_USE_AVX2 1
#include <immintrin.h>
#elif defined(__AVX2__) && defined(__FMA__)
#define AHC_USE_AVX2 1
#include <immintrin.h>
#else
#define AHC_USE_AVX2 0
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace std;

namespace {{

constexpr int N = 10;
constexpr int HW = N * N;
constexpr int T = 100;
constexpr int MAX_PLAYERS = 8;
constexpr int MAX_LEVEL = 5;
constexpr int NUM_PLANES = 154;
constexpr int TYPED_NUM_PLANES = NUM_PLANES + 2;
constexpr int ACTION_FEATURE_DIM = 17;
constexpr int PF_PARTICLES = {pf_particles};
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
constexpr int PLAYER_AGG_OWNER_LEVEL_SUM = 0;
constexpr int PLAYER_AGG_OWNER_LEVEL_VALUE_SUM = 1;
constexpr int PLAYER_AGG_COMP_LEVEL_SUM = 2;
constexpr int PLAYER_AGG_COMP_LEVEL_VALUE_SUM = 3;

constexpr int MODEL_CHANNELS = {channels};
constexpr int MODEL_VALUE_CHANNELS = {v_channels};
constexpr int MODEL_BLOCKS = {blocks};
constexpr int MODEL_GROUPS = {groups};
constexpr int MODEL_VALUE_GROUPS = {v_groups};
constexpr int MODEL_KERNEL_SIZE = {kernel_size};
constexpr bool MODEL_GLOBAL_CONTEXT = {"true" if global_context else "false"};
constexpr bool MODEL_GRID_ATTENTION = {"true" if grid_attention else "false"};
constexpr float RESIDUAL_BRANCH_SCALE = 1.0f / static_cast<float>(MODEL_BLOCKS + (MODEL_GRID_ATTENTION ? 1 : 0));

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
constexpr double SEARCH_RESERVE_MS_PER_TURN = {reserve_ms_per_turn:.4f};
constexpr double SEARCH_MIN_MS_1STEP = {min_ms_per_turn_1step:.4f};
constexpr double SEARCH_MIN_MS_THROTTLE = {min_ms_per_turn_throttle:.4f};
constexpr double SEARCH_MIN_MS_2STEP = {min_ms_per_turn_2step:.4f};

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

const string kBase91Alphabet =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    "!#$%&()*+,./:;<=>?@[]^_`{{|}}~\\"";

const string kEncodedModel =
{encoded_chunks};

vector<unsigned char> decode_base91(const string& encoded) {{
    array<int, 256> table;
    table.fill(-1);
    for (int i = 0; i < static_cast<int>(kBase91Alphabet.size()); ++i) {{
        table[static_cast<unsigned char>(kBase91Alphabet[i])] = i;
    }}
    vector<unsigned char> out;
    out.reserve(encoded.size() * 13 / 16 + 16);
    int v = -1;
    uint32_t b = 0;
    int n = 0;
    for (unsigned char ch : encoded) {{
        int d = table[ch];
        if (d < 0) continue;
        if (v < 0) {{
            v = d;
        }} else {{
            v += d * 91;
            b |= static_cast<uint32_t>(v) << n;
            n += (v & 8191) > 88 ? 13 : 14;
            do {{
                out.push_back(static_cast<unsigned char>(b & 255));
                b >>= 8;
                n -= 8;
            }} while (n > 7);
            v = -1;
        }}
    }}
    if (v >= 0) out.push_back(static_cast<unsigned char>((b | (static_cast<uint32_t>(v) << n)) & 255));
    return out;
}}

inline float fp16_to_fp32(uint16_t h) {{
    uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t frac = h & 0x3FF;
    uint32_t f = 0;
    if (exp == 0) {{
        if (frac == 0) {{
            f = sign;
        }} else {{
            exp = 1;
            while ((frac & 0x400) == 0) {{
                frac <<= 1;
                --exp;
            }}
            frac &= 0x3FF;
            f = sign | ((exp + 112) << 23) | (frac << 13);
        }}
    }} else if (exp == 31) {{
        f = sign | 0x7F800000u | (frac << 13);
    }} else {{
        f = sign | ((exp + 112) << 23) | (frac << 13);
    }}
    float out = 0.0f;
    memcpy(&out, &f, sizeof(out));
    return out;
}}

struct Q4Reader {{
    const vector<unsigned char>& data;
    size_t pos = 0;
    explicit Q4Reader(const vector<unsigned char>& src, int blocks_count, bool has_gc, bool has_ga) : data(src) {{
        static const char kMagic[8] = {{'A', 'H', 'C', '0', '6', '1', 'Q', '4'}};
        if (data.size() < 11 || memcmp(data.data(), kMagic, 8) != 0) throw runtime_error("invalid q4 header");
        pos = 8;
        if (data.at(pos++) != 5) throw runtime_error("unsupported q4 version");
        uint16_t count = u16();
        uint16_t expected = static_cast<uint16_t>(
            (has_gc ? (46 + 26 * blocks_count) : (46 + 18 * blocks_count)) + (has_ga ? 14 : 0)
        );
        if (count != expected) throw runtime_error("q4 tensor count mismatch");
    }}
    uint16_t u16() {{
        uint16_t v = static_cast<uint16_t>(data.at(pos)) | (static_cast<uint16_t>(data.at(pos + 1)) << 8);
        pos += 2;
        return v;
    }}
    uint32_t u32() {{
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(data.at(pos++)) << (8 * i);
        return v;
    }}
    float f16() {{ return fp16_to_fp32(u16()); }}
    float f32() {{
        uint32_t bits = u32();
        float v = 0.0f;
        memcpy(&v, &bits, sizeof(v));
        return v;
    }}
    vector<float> take(size_t expected_numel) {{
        unsigned char mode = data.at(pos++);
        uint32_t numel = u32();
        if (numel != expected_numel) throw runtime_error("q4 tensor shape mismatch");
        vector<float> values(numel);
        if (mode == 1) {{
            for (uint32_t i = 0; i < numel; ++i) values[i] = f16();
        }} else if (mode == 2) {{
            size_t ng = (numel + 127) / 128;
            size_t codes_pos = pos;
            pos += numel;
            vector<float> scales(ng);
            for (size_t g = 0; g < ng; ++g) scales[g] = f32();
            for (uint32_t i = 0; i < numel; ++i) {{
                int8_t q = static_cast<int8_t>(data.at(codes_pos + i));
                values[i] = static_cast<float>(q) * scales[i / 128];
            }}
        }} else if (mode == 0) {{
            size_t ng = (numel + 127) / 128;
            size_t pbytes = (numel + 1) / 2;
            size_t codes_pos = pos;
            pos += pbytes;
            vector<float> scales(ng);
            for (size_t g = 0; g < ng; ++g) scales[g] = f16();
            for (uint32_t i = 0; i < numel; ++i) {{
                unsigned char byte = data.at(codes_pos + i / 2);
                int q = (i % 2 == 0) ? (byte & 15) : (byte >> 4);
                if (q >= 8) q -= 16;
                values[i] = static_cast<float>(q) * scales[i / 128];
            }}
        }} else {{
            throw runtime_error("unsupported q4 tensor mode");
        }}
        return values;
    }}
}};

// Pre-transposed linear layer: W_T is [K, N_out] row-major for contiguous AVX2 FMA.
struct LinearWT {{
    int in_f = 0;
    int out_f = 0;
    vector<float> wt;
    vector<float> bias;

    void load(Q4Reader& r, int out_dim, int in_dim, bool has_bias = true) {{
        in_f = in_dim;
        out_f = out_dim;
        vector<float> w = r.take(static_cast<size_t>(out_dim) * in_dim);
        wt.resize(static_cast<size_t>(in_dim) * out_dim);
        for (int o = 0; o < out_dim; ++o) {{
            for (int i = 0; i < in_dim; ++i) {{
                wt[static_cast<size_t>(i) * out_dim + o] = w[static_cast<size_t>(o) * in_dim + i];
            }}
        }}
        if (has_bias) {{
            bias = r.take(static_cast<size_t>(out_dim));
        }} else {{
            bias.assign(out_dim, 0.0f);
        }}
    }}
}};

inline float exact_gelu(float x) {{
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}}

#if AHC_USE_AVX2
// Fast AVX2 GELU using Abramowitz-Stegun 7.1.26 erf approximation (max abs err < 1.5e-7)
inline __m256 fast_gelu_avx2(__m256 x) {{
    const __m256 inv_sqrt2 = _mm256_set1_ps(0.7071067811865475244f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 z = _mm256_mul_ps(x, inv_sqrt2);
    __m256 az = _mm256_andnot_ps(sign_mask, z);
    __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(_mm256_set1_ps(0.3275911f), az, one));
    __m256 p = _mm256_set1_ps(1.061405429f);
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.453152027f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.421413741f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.284496736f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.254829592f));
    p = _mm256_mul_ps(p, t);
    // Fast exp(-az^2) via range reduction
    __m256 u = _mm256_mul_ps(_mm256_mul_ps(az, az), _mm256_set1_ps(-1.0f));
    u = _mm256_max_ps(u, _mm256_set1_ps(-87.0f));
    __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    __m256 kf = _mm256_round_ps(_mm256_mul_ps(u, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fmadd_ps(kf, _mm256_set1_ps(-0.6931471805599453f), u);
    __m256 ep = _mm256_set1_ps(0.0013888889f);
    ep = _mm256_fmadd_ps(ep, r, _mm256_set1_ps(0.0083333333f));
    ep = _mm256_fmadd_ps(ep, r, _mm256_set1_ps(0.0416666667f));
    ep = _mm256_fmadd_ps(ep, r, _mm256_set1_ps(0.1666666667f));
    ep = _mm256_fmadd_ps(ep, r, _mm256_set1_ps(0.5f));
    ep = _mm256_fmadd_ps(ep, r, one);
    ep = _mm256_fmadd_ps(ep, r, one);
    __m256i ki = _mm256_cvtps_epi32(kf);
    __m256i pow2 = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    __m256 exp_neg_z2 = _mm256_mul_ps(ep, _mm256_castsi256_ps(pow2));
    __m256 erf_abs = _mm256_fnmadd_ps(p, exp_neg_z2, one);
    __m256 erf_z = _mm256_or_ps(erf_abs, _mm256_and_ps(z, sign_mask));
    return _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, erf_z));
}}
#endif

// Fast GEMM: Y[M, N] = X[M, K] * W_T[K, N] + bias[N]
// N-outer blocking keeps WT[:, n:n+16] hot in L1 cache while streaming rows of X.
void gemm_wt(
    const float* __restrict__ X,
    const float* __restrict__ WT,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int M, int K, int N_out,
    bool apply_relu = false,
    bool apply_gelu = false
) {{
#if AHC_USE_AVX2
    if ((N_out & 15) == 0) {{
        // Pack panel of WT[:, n:n+16] into contiguous [K, 16] stack/heap buffer for L1 hit rate
        alignas(32) float wpanel[1024 * 16];
        const bool use_panel = (K <= 1024 && M >= 16);
        for (int n = 0; n < N_out; n += 16) {{
            const float* wbase = WT + n;
            int wstride = N_out;
            if (use_panel) {{
                for (int k = 0; k < K; ++k) {{
                    _mm256_store_ps(wpanel + k * 16, _mm256_loadu_ps(WT + static_cast<size_t>(k) * N_out + n));
                    _mm256_store_ps(wpanel + k * 16 + 8, _mm256_loadu_ps(WT + static_cast<size_t>(k) * N_out + n + 8));
                }}
                wbase = wpanel;
                wstride = 16;
            }}
            __m256 b0 = bias ? _mm256_loadu_ps(bias + n) : _mm256_setzero_ps();
            __m256 b1 = bias ? _mm256_loadu_ps(bias + n + 8) : _mm256_setzero_ps();
            int m = 0;
            for (; m + 5 < M; m += 6) {{
                const float* x0 = X + static_cast<size_t>(m) * K;
                const float* x1 = x0 + K;
                const float* x2 = x1 + K;
                const float* x3 = x2 + K;
                const float* x4 = x3 + K;
                const float* x5 = x4 + K;
                __m256 c00 = b0, c01 = b1;
                __m256 c10 = b0, c11 = b1;
                __m256 c20 = b0, c21 = b1;
                __m256 c30 = b0, c31 = b1;
                __m256 c40 = b0, c41 = b1;
                __m256 c50 = b0, c51 = b1;
                const float* wp = wbase;
                for (int k = 0; k < K; ++k, wp += wstride) {{
                    __m256 w0 = _mm256_loadu_ps(wp);
                    __m256 w1 = _mm256_loadu_ps(wp + 8);
                    __m256 a0 = _mm256_set1_ps(x0[k]);
                    c00 = _mm256_fmadd_ps(a0, w0, c00); c01 = _mm256_fmadd_ps(a0, w1, c01);
                    __m256 a1 = _mm256_set1_ps(x1[k]);
                    c10 = _mm256_fmadd_ps(a1, w0, c10); c11 = _mm256_fmadd_ps(a1, w1, c11);
                    __m256 a2 = _mm256_set1_ps(x2[k]);
                    c20 = _mm256_fmadd_ps(a2, w0, c20); c21 = _mm256_fmadd_ps(a2, w1, c21);
                    __m256 a3 = _mm256_set1_ps(x3[k]);
                    c30 = _mm256_fmadd_ps(a3, w0, c30); c31 = _mm256_fmadd_ps(a3, w1, c31);
                    __m256 a4 = _mm256_set1_ps(x4[k]);
                    c40 = _mm256_fmadd_ps(a4, w0, c40); c41 = _mm256_fmadd_ps(a4, w1, c41);
                    __m256 a5 = _mm256_set1_ps(x5[k]);
                    c50 = _mm256_fmadd_ps(a5, w0, c50); c51 = _mm256_fmadd_ps(a5, w1, c51);
                }}
                if (apply_relu) {{
                    __m256 z = _mm256_setzero_ps();
                    c00 = _mm256_max_ps(c00, z); c01 = _mm256_max_ps(c01, z);
                    c10 = _mm256_max_ps(c10, z); c11 = _mm256_max_ps(c11, z);
                    c20 = _mm256_max_ps(c20, z); c21 = _mm256_max_ps(c21, z);
                    c30 = _mm256_max_ps(c30, z); c31 = _mm256_max_ps(c31, z);
                    c40 = _mm256_max_ps(c40, z); c41 = _mm256_max_ps(c41, z);
                    c50 = _mm256_max_ps(c50, z); c51 = _mm256_max_ps(c51, z);
                }} else if (apply_gelu) {{
                    c00 = fast_gelu_avx2(c00); c01 = fast_gelu_avx2(c01);
                    c10 = fast_gelu_avx2(c10); c11 = fast_gelu_avx2(c11);
                    c20 = fast_gelu_avx2(c20); c21 = fast_gelu_avx2(c21);
                    c30 = fast_gelu_avx2(c30); c31 = fast_gelu_avx2(c31);
                    c40 = fast_gelu_avx2(c40); c41 = fast_gelu_avx2(c41);
                    c50 = fast_gelu_avx2(c50); c51 = fast_gelu_avx2(c51);
                }}
                float* y0 = Y + static_cast<size_t>(m) * N_out + n;
                float* y1 = y0 + N_out;
                float* y2 = y1 + N_out;
                float* y3 = y2 + N_out;
                float* y4 = y3 + N_out;
                float* y5 = y4 + N_out;
                _mm256_storeu_ps(y0, c00); _mm256_storeu_ps(y0 + 8, c01);
                _mm256_storeu_ps(y1, c10); _mm256_storeu_ps(y1 + 8, c11);
                _mm256_storeu_ps(y2, c20); _mm256_storeu_ps(y2 + 8, c21);
                _mm256_storeu_ps(y3, c30); _mm256_storeu_ps(y3 + 8, c31);
                _mm256_storeu_ps(y4, c40); _mm256_storeu_ps(y4 + 8, c41);
                _mm256_storeu_ps(y5, c50); _mm256_storeu_ps(y5 + 8, c51);
            }}
            for (; m < M; ++m) {{
                const float* xm = X + static_cast<size_t>(m) * K;
                __m256 c0 = b0, c1 = b1;
                const float* wp = wbase;
                for (int k = 0; k < K; ++k, wp += wstride) {{
                    __m256 a = _mm256_set1_ps(xm[k]);
                    c0 = _mm256_fmadd_ps(a, _mm256_loadu_ps(wp), c0);
                    c1 = _mm256_fmadd_ps(a, _mm256_loadu_ps(wp + 8), c1);
                }}
                if (apply_relu) {{
                    __m256 z = _mm256_setzero_ps();
                    c0 = _mm256_max_ps(c0, z);
                    c1 = _mm256_max_ps(c1, z);
                }} else if (apply_gelu) {{
                    c0 = fast_gelu_avx2(c0);
                    c1 = fast_gelu_avx2(c1);
                }}
                float* ym = Y + static_cast<size_t>(m) * N_out + n;
                _mm256_storeu_ps(ym, c0);
                _mm256_storeu_ps(ym + 8, c1);
            }}
        }}
        return;
    }}
#endif
    for (int m = 0; m < M; ++m) {{
        const float* xm = X + static_cast<size_t>(m) * K;
        float* ym = Y + static_cast<size_t>(m) * N_out;
        for (int n = 0; n < N_out; ++n) ym[n] = bias ? bias[n] : 0.0f;
        for (int k = 0; k < K; ++k) {{
            float a = xm[k];
            const float* wp = WT + static_cast<size_t>(k) * N_out;
            for (int n = 0; n < N_out; ++n) ym[n] += a * wp[n];
        }}
        if (apply_relu) {{
            for (int n = 0; n < N_out; ++n) if (ym[n] < 0.0f) ym[n] = 0.0f;
        }} else if (apply_gelu) {{
            for (int n = 0; n < N_out; ++n) ym[n] = exact_gelu(ym[n]);
        }}
    }}
}}

inline void linear_fwd(
    const float* X, const LinearWT& L, float* Y, int M,
    bool apply_relu = false, bool apply_gelu = false
) {{
    gemm_wt(X, L.wt.data(), L.bias.data(), Y, M, L.in_f, L.out_f, apply_relu, apply_gelu);
}}

void layer_norm_inplace(float* X, const float* w, const float* b, int M, int C) {{
    const float inv_c = 1.0f / static_cast<float>(C);
    for (int m = 0; m < M; ++m) {{
        float* row = X + static_cast<size_t>(m) * C;
        float sum = 0.0f;
        for (int c = 0; c < C; ++c) sum += row[c];
        float mean = sum * inv_c;
        float var = 0.0f;
        for (int c = 0; c < C; ++c) {{
            float d = row[c] - mean;
            var += d * d;
        }}
        float inv_std = 1.0f / sqrtf(var * inv_c + 1e-5f);
        for (int c = 0; c < C; ++c) {{
            row[c] = (row[c] - mean) * inv_std * w[c] + b[c];
        }}
    }}
}}

void group_norm_relu_nhwc(float* X, const float* w, const float* b, int B, int G, int C) {{
    const int cpg = C / G;
    const float inv_n = 1.0f / static_cast<float>(HW * cpg);
    for (int bi = 0; bi < B; ++bi) {{
        float* xb = X + static_cast<size_t>(bi) * HW * C;
        for (int g = 0; g < G; ++g) {{
            int c0 = g * cpg;
            float sum = 0.0f;
            for (int i = 0; i < HW; ++i) {{
                const float* p = xb + i * C + c0;
                for (int c = 0; c < cpg; ++c) sum += p[c];
            }}
            float mean = sum * inv_n;
            float var = 0.0f;
            for (int i = 0; i < HW; ++i) {{
                const float* p = xb + i * C + c0;
                for (int c = 0; c < cpg; ++c) {{
                    float d = p[c] - mean;
                    var += d * d;
                }}
            }}
            float inv_std = 1.0f / sqrtf(var * inv_n + 1e-5f);
            for (int i = 0; i < HW; ++i) {{
                float* p = xb + i * C + c0;
                for (int c = 0; c < cpg; ++c) {{
                    float v = (p[c] - mean) * inv_std * w[c0 + c] + b[c0 + c];
                    p[c] = v > 0.0f ? v : 0.0f;
                }}
            }}
        }}
    }}
}}

struct ConvNeXtBlock {{
    int channels = 0;
    int kernel_size = 3;
    bool global_context = false;
    float branch_scale = 0.25f;
    vector<float> layer_scale;
    vector<float> dw_w;  // [K*K, C]
    vector<float> dw_b;  // [C]
    vector<float> norm_w, norm_b;
    LinearWT pw1, pw2;
    LinearWT gc1, gc2;

    void load(Q4Reader& r, int ch, int ks, bool gc, float bscale) {{
        channels = ch;
        kernel_size = ks;
        global_context = gc;
        branch_scale = bscale;
        layer_scale = r.take(ch);
        vector<float> raw_dw = r.take(static_cast<size_t>(ch) * ks * ks);
        dw_w.resize(static_cast<size_t>(ks * ks) * ch);
        for (int c = 0; c < ch; ++c) {{
            for (int k = 0; k < ks * ks; ++k) {{
                dw_w[static_cast<size_t>(k) * ch + c] = raw_dw[static_cast<size_t>(c) * ks * ks + k];
            }}
        }}
        dw_b = r.take(ch);
        norm_w = r.take(ch);
        norm_b = r.take(ch);
        pw1.load(r, ch * 4, ch);
        pw2.load(r, ch, ch * 4);
        if (gc) {{
            int gc_h = max(16, ch / 2);
            gc1.load(r, gc_h, ch * 2);
            gc2.load(r, ch, gc_h);
        }}
    }}

    void forward_inplace(float* x, int B, vector<float>& buf1, vector<float>& buf2) const {{
        const int C = channels;
        const int pad = kernel_size / 2;
        const int M = B * HW;
        buf1.resize(static_cast<size_t>(M) * C);
        // Depthwise conv2d in NHWC
        for (int bi = 0; bi < B; ++bi) {{
            const float* src_b = x + static_cast<size_t>(bi) * HW * C;
            float* dst_b = buf1.data() + static_cast<size_t>(bi) * HW * C;
            for (int r = 0; r < N; ++r) {{
                for (int c = 0; c < N; ++c) {{
                    float* out = dst_b + (r * N + c) * C;
                    memcpy(out, dw_b.data(), sizeof(float) * C);
                    for (int dr = -pad; dr <= pad; ++dr) {{
                        int nr = r + dr;
                        if (nr < 0 || nr >= N) continue;
                        for (int dc = -pad; dc <= pad; ++dc) {{
                            int nc = c + dc;
                            if (nc < 0 || nc >= N) continue;
                            const float* in = src_b + (nr * N + nc) * C;
                            const float* w = dw_w.data() + static_cast<size_t>((dr + pad) * kernel_size + (dc + pad)) * C;
                            for (int ch = 0; ch < C; ++ch) out[ch] += in[ch] * w[ch];
                        }}
                    }}
                }}
            }}
        }}
        vector<float> gates;
        if (global_context) {{
            vector<float> gc_in(static_cast<size_t>(B) * C * 2);
            for (int bi = 0; bi < B; ++bi) {{
                const float* xb = buf1.data() + static_cast<size_t>(bi) * HW * C;
                float* gmean = gc_in.data() + static_cast<size_t>(bi) * C * 2;
                float* gmax = gmean + C;
                memcpy(gmean, xb, sizeof(float) * C);
                memcpy(gmax, xb, sizeof(float) * C);
                for (int i = 1; i < HW; ++i) {{
                    const float* p = xb + i * C;
                    for (int ch = 0; ch < C; ++ch) {{
                        gmean[ch] += p[ch];
                        if (p[ch] > gmax[ch]) gmax[ch] = p[ch];
                    }}
                }}
                for (int ch = 0; ch < C; ++ch) gmean[ch] *= 0.01f;
            }}
            vector<float> gch(static_cast<size_t>(B) * gc1.out_f);
            linear_fwd(gc_in.data(), gc1, gch.data(), B, false, true);
            gates.resize(static_cast<size_t>(B) * C);
            linear_fwd(gch.data(), gc2, gates.data(), B, false, false);
            for (float& v : gates) v = 1.0f / (1.0f + expf(-v));
        }}
        layer_norm_inplace(buf1.data(), norm_w.data(), norm_b.data(), M, C);
        buf2.resize(static_cast<size_t>(M) * C * 4);
        linear_fwd(buf1.data(), pw1, buf2.data(), M, false, true);
        linear_fwd(buf2.data(), pw2, buf1.data(), M, false, false);
        const float one_minus_s = 1.0f - branch_scale;
        for (int bi = 0; bi < B; ++bi) {{
            float* xb = x + static_cast<size_t>(bi) * HW * C;
            const float* yb = buf1.data() + static_cast<size_t>(bi) * HW * C;
            const float* gb = global_context ? (gates.data() + static_cast<size_t>(bi) * C) : nullptr;
            for (int i = 0; i < HW; ++i) {{
                float* xp = xb + i * C;
                const float* yp = yb + i * C;
                for (int ch = 0; ch < C; ++ch) {{
                    float v = yp[ch] * layer_scale[ch];
                    if (gb) v *= gb[ch];
                    xp[ch] = one_minus_s * xp[ch] + branch_scale * v;
                }}
            }}
        }}
    }}
}};

struct GridAttentionBlock {{
    int channels = 0;
    int num_heads = 4;
    float branch_scale = 0.2f;
    vector<float> norm_w, norm_b;
    LinearWT qkv, proj;
    vector<float> layer_scale;

    void load(Q4Reader& r, int ch, float bscale) {{
        channels = ch;
        branch_scale = bscale;
        norm_w = r.take(ch);
        norm_b = r.take(ch);
        qkv.load(r, ch * 3, ch);
        proj.load(r, ch, ch);
        layer_scale = r.take(ch);
    }}

    void forward_inplace(float* x, int B, vector<float>& buf1, vector<float>& buf2) const {{
        const int C = channels;
        const int H = num_heads;
        const int D = C / H;
        const float scale = 1.0f / sqrtf(static_cast<float>(D));
        const int M = B * HW;
        buf1.assign(x, x + static_cast<size_t>(M) * C);
        layer_norm_inplace(buf1.data(), norm_w.data(), norm_b.data(), M, C);
        buf2.resize(static_cast<size_t>(M) * C * 3);
        linear_fwd(buf1.data(), qkv, buf2.data(), M, false, false);

        // 4-head SDPA in NHWC
        array<float, HW> scores;
        for (int bi = 0; bi < B; ++bi) {{
            const float* qkv_b = buf2.data() + static_cast<size_t>(bi) * HW * C * 3;
            float* out_b = buf1.data() + static_cast<size_t>(bi) * HW * C;
            for (int h = 0; h < H; ++h) {{
                const int ho = h * D;
                for (int i = 0; i < HW; ++i) {{
                    const float* qi = qkv_b + i * (3 * C) + ho;
                    float max_s = -1e30f;
                    for (int j = 0; j < HW; ++j) {{
                        const float* kj = qkv_b + j * (3 * C) + C + ho;
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) dot += qi[d] * kj[d];
                        float s = dot * scale;
                        scores[j] = s;
                        if (s > max_s) max_s = s;
                    }}
                    float sum_e = 0.0f;
                    for (int j = 0; j < HW; ++j) {{
                        float e = expf(scores[j] - max_s);
                        scores[j] = e;
                        sum_e += e;
                    }}
                    float inv_sum = 1.0f / sum_e;
                    float* oi = out_b + i * C + ho;
                    for (int d = 0; d < D; ++d) oi[d] = 0.0f;
                    for (int j = 0; j < HW; ++j) {{
                        float a = scores[j] * inv_sum;
                        const float* vj = qkv_b + j * (3 * C) + 2 * C + ho;
                        for (int d = 0; d < D; ++d) oi[d] += a * vj[d];
                    }}
                }}
            }}
        }}
        buf2.resize(static_cast<size_t>(M) * C);
        linear_fwd(buf1.data(), proj, buf2.data(), M, false, false);
        const float one_minus_s = 1.0f - branch_scale;
        for (int m = 0; m < M; ++m) {{
            float* xp = x + static_cast<size_t>(m) * C;
            const float* yp = buf2.data() + static_cast<size_t>(m) * C;
            for (int c = 0; c < C; ++c) {{
                xp[c] = one_minus_s * xp[c] + branch_scale * (yp[c] * layer_scale[c]);
            }}
        }}
    }}
}};

struct PurePolicyValueModel {{
    int ch = MODEL_CHANNELS;
    int v_ch = MODEL_VALUE_CHANNELS;
    int num_blocks = MODEL_BLOCKS;
    int groups = MODEL_GROUPS;
    int v_groups = MODEL_VALUE_GROUPS;
    int ks = MODEL_KERNEL_SIZE;
    bool gc = MODEL_GLOBAL_CONTEXT;
    bool ga = MODEL_GRID_ATTENTION;

    // Policy weights
    vector<float> owner_emb, level_emb, pos_emb;
    LinearWT cell_enc1, cell_enc2;
    vector<float> trunk_wt;  // [9*C, C]
    vector<float> trunk_nw, trunk_nb;
    vector<ConvNeXtBlock> blocks;
    GridAttentionBlock grid_attn;
    LinearWT q_mlp1, q_mlp2;
    vector<float> q_nw, q_nb;
    LinearWT k_mlp1, k_mlp2, rel_proj;
    vector<float> k_nw, k_nb;
    vector<float> readout_w;
    float readout_gain = 1.0f;

    // Value weights
    vector<float> v_owner_emb, v_level_emb, v_pos_emb;
    LinearWT v_cell_enc1, v_cell_enc2;
    vector<float> v_trunk_wt;  // [9*VC, VC]
    vector<float> v_trunk_nw, v_trunk_nb;
    vector<ConvNeXtBlock> v_blocks;
    GridAttentionBlock v_grid_attn;
    int player_emb = 8;
    LinearWT v_cplayer, v_cenc, v_mlp1, v_mlp2;
    vector<float> v_readout_w;
    float v_readout_gain = 1.0f;

    // Obs normalizer
    vector<float> mean, invstd;

    // Reusable scratch buffers
    mutable vector<float> s_xnorm, s_typed, s_act, s_b1, s_b2, s_im2col;

    static vector<float> load_conv3x3_wt(Q4Reader& r, int c) {{
        // PyTorch [C_out, C_in, 3, 3] -> [9 * C_in, C_out]
        vector<float> raw = r.take(static_cast<size_t>(c) * c * 9);
        vector<float> wt(static_cast<size_t>(9 * c) * c);
        for (int co = 0; co < c; ++co) {{
            for (int ci = 0; ci < c; ++ci) {{
                for (int k = 0; k < 9; ++k) {{
                    wt[static_cast<size_t>(k * c + ci) * c + co] =
                        raw[(static_cast<size_t>(co) * c + ci) * 9 + k];
                }}
            }}
        }}
        return wt;
    }}

    explicit PurePolicyValueModel(const vector<unsigned char>& bytes) {{
        Q4Reader r(bytes, num_blocks, gc, ga);
        const float bscale = RESIDUAL_BRANCH_SCALE;
        owner_emb = r.take(81);
        level_emb = r.take(36);
        pos_emb = r.take(81);
        cell_enc1.load(r, ch * 4, TYPED_NUM_PLANES);
        cell_enc2.load(r, ch, ch * 4);
        trunk_wt = load_conv3x3_wt(r, ch);
        trunk_nw = r.take(ch);
        trunk_nb = r.take(ch);
        blocks.resize(num_blocks);
        for (int i = 0; i < num_blocks; ++i) blocks[i].load(r, ch, ks, gc, bscale);
        if (ga) grid_attn.load(r, ch, bscale);
        q_mlp1.load(r, ch * 2, ch * 3);
        q_mlp2.load(r, ch, ch * 2);
        q_nw = r.take(ch);
        q_nb = r.take(ch);
        k_mlp1.load(r, ch, ch + ACTION_FEATURE_DIM);
        k_mlp2.load(r, ch, ch);
        rel_proj.load(r, ch, ch);
        k_nw = r.take(ch);
        k_nb = r.take(ch);
        readout_w = r.take(ch);
        readout_gain = r.take(1)[0];

        v_owner_emb = r.take(81);
        v_level_emb = r.take(36);
        v_pos_emb = r.take(81);
        v_cell_enc1.load(r, v_ch * 4, TYPED_NUM_PLANES);
        v_cell_enc2.load(r, v_ch, v_ch * 4);
        v_trunk_wt = load_conv3x3_wt(r, v_ch);
        v_trunk_nw = r.take(v_ch);
        v_trunk_nb = r.take(v_ch);
        v_blocks.resize(num_blocks);
        for (int i = 0; i < num_blocks; ++i) v_blocks[i].load(r, v_ch, ks, gc, bscale);
        if (ga) v_grid_attn.load(r, v_ch, bscale);
        player_emb = max(v_ch / MAX_PLAYERS, 8);
        v_cplayer.load(r, player_emb, 5);
        v_cenc.load(r, v_ch, MAX_PLAYERS * player_emb);
        v_mlp1.load(r, v_ch * 2, v_ch * 3 + NUM_PLANES * 2);
        v_mlp2.load(r, v_ch * 2, v_ch * 2);
        v_readout_w = r.take(v_ch * 2);
        v_readout_gain = r.take(1)[0];

        mean = r.take(NUM_PLANES);
        invstd = r.take(NUM_PLANES);
        if (r.pos != bytes.size()) throw runtime_error("q4 model has trailing data");
    }}

    void build_norm_and_typed(
        const vector<vector<float>>& batch_planes,
        const vector<float>& o_emb,
        const vector<float>& l_emb,
        const vector<float>& p_emb
    ) const {{
        const int B = static_cast<int>(batch_planes.size());
        s_xnorm.resize(static_cast<size_t>(B) * NUM_PLANES * HW);
        s_typed.resize(static_cast<size_t>(B) * HW * TYPED_NUM_PLANES);
        for (int bi = 0; bi < B; ++bi) {{
            const float* raw = batch_planes[bi].data();
            float* xn = s_xnorm.data() + static_cast<size_t>(bi) * NUM_PLANES * HW;
            for (int p = 0; p < NUM_PLANES; ++p) {{
                const float m = mean[p];
                const float iv = invstd[p];
                const float* rp = raw + p * HW;
                float* xp = xn + p * HW;
                for (int i = 0; i < HW; ++i) xp[i] = (rp[i] - m) * iv;
            }}
            float* ty = s_typed.data() + static_cast<size_t>(bi) * HW * TYPED_NUM_PLANES;
            for (int i = 0; i < HW; ++i) {{
                float* dst = ty + i * TYPED_NUM_PLANES;
                dst[0] = xn[i];
                // Owner [1..9] -> 9x9
                float ow[9];
                for (int k = 0; k < 9; ++k) ow[k] = xn[(1 + k) * HW + i];
                for (int o = 0; o < 9; ++o) {{
                    float s = 0.0f;
                    for (int k = 0; k < 9; ++k) s += ow[k] * o_emb[k * 9 + o];
                    dst[1 + o] = s;
                }}
                // Level [10..14] + zero -> 6x6
                float lv[6];
                float lsum = 0.0f;
                for (int k = 0; k < 5; ++k) {{ lv[k + 1] = xn[(10 + k) * HW + i]; lsum += lv[k + 1]; }}
                lv[0] = 1.0f - lsum;
                for (int o = 0; o < 6; ++o) {{
                    float s = 0.0f;
                    for (int k = 0; k < 6; ++k) s += lv[k] * l_emb[k * 6 + o];
                    dst[10 + o] = s;
                }}
                // Position [15..22] + zero -> 9x9
                float po[9];
                float psum = 0.0f;
                for (int k = 0; k < 8; ++k) {{ po[k + 1] = xn[(15 + k) * HW + i]; psum += po[k + 1]; }}
                po[0] = 1.0f - psum;
                for (int o = 0; o < 9; ++o) {{
                    float s = 0.0f;
                    for (int k = 0; k < 9; ++k) s += po[k] * p_emb[k * 9 + o];
                    dst[16 + o] = s;
                }}
                for (int p = 23; p < NUM_PLANES; ++p) dst[25 + (p - 23)] = xn[p * HW + i];
            }}
        }}
    }}

    void run_stem_and_trunk(
        int B, int C, int G,
        const LinearWT& ce1, const LinearWT& ce2,
        const vector<float>& twt, const vector<float>& tnw, const vector<float>& tnb,
        const vector<ConvNeXtBlock>& blks,
        const GridAttentionBlock& gattn
    ) const {{
        const int M = B * HW;
        s_b1.resize(static_cast<size_t>(M) * C * 4);
        linear_fwd(s_typed.data(), ce1, s_b1.data(), M, false, true);
        s_act.resize(static_cast<size_t>(M) * C);
        linear_fwd(s_b1.data(), ce2, s_act.data(), M, false, false);

        // Stem 3x3 conv via im2col + GEMM
        s_im2col.assign(static_cast<size_t>(M) * 9 * C, 0.0f);
        for (int bi = 0; bi < B; ++bi) {{
            const float* src_b = s_act.data() + static_cast<size_t>(bi) * HW * C;
            float* col_b = s_im2col.data() + static_cast<size_t>(bi) * HW * 9 * C;
            for (int r = 0; r < N; ++r) {{
                for (int c = 0; c < N; ++c) {{
                    float* dst = col_b + static_cast<size_t>(r * N + c) * 9 * C;
                    for (int dr = -1; dr <= 1; ++dr) {{
                        int nr = r + dr;
                        if (nr < 0 || nr >= N) continue;
                        for (int dc = -1; dc <= 1; ++dc) {{
                            int nc = c + dc;
                            if (nc < 0 || nc >= N) continue;
                            int k = (dr + 1) * 3 + (dc + 1);
                            memcpy(dst + k * C, src_b + (nr * N + nc) * C, sizeof(float) * C);
                        }}
                    }}
                }}
            }}
        }}
        gemm_wt(s_im2col.data(), twt.data(), nullptr, s_act.data(), M, 9 * C, C, false, false);
        group_norm_relu_nhwc(s_act.data(), tnw.data(), tnb.data(), B, G, C);
        for (const auto& blk : blks) blk.forward_inplace(s_act.data(), B, s_b1, s_b2);
        if (ga) gattn.forward_inplace(s_act.data(), B, s_b1, s_b2);
    }}

    vector<float> forward_policy(
        const vector<vector<float>>& batch_planes,
        const vector<vector<float>>& batch_afs
    ) const {{
        const int B = static_cast<int>(batch_planes.size());
        const int C = ch;
        build_norm_and_typed(batch_planes, owner_emb, level_emb, pos_emb);
        run_stem_and_trunk(B, C, groups, cell_enc1, cell_enc2, trunk_wt, trunk_nw, trunk_nb, blocks, grid_attn);

        // Global context [B, 3*C]: avg_h, max_h, pos0_h
        vector<float> gctx(static_cast<size_t>(B) * 3 * C, 0.0f);
        for (int bi = 0; bi < B; ++bi) {{
            const float* xb = s_act.data() + static_cast<size_t>(bi) * HW * C;
            const float* p0m = s_xnorm.data() + (static_cast<size_t>(bi) * NUM_PLANES + 15) * HW;
            float* avg_h = gctx.data() + static_cast<size_t>(bi) * 3 * C;
            float* max_h = avg_h + C;
            float* pos0_h = max_h + C;
            memcpy(max_h, xb, sizeof(float) * C);
            for (int i = 0; i < HW; ++i) {{
                const float* p = xb + i * C;
                const float m0 = p0m[i];
                for (int c = 0; c < C; ++c) {{
                    avg_h[c] += p[c];
                    if (p[c] > max_h[c]) max_h[c] = p[c];
                    pos0_h[c] += p[c] * m0;
                }}
            }}
            for (int c = 0; c < C; ++c) avg_h[c] *= 0.01f;
        }}
        vector<float> q1(static_cast<size_t>(B) * C * 2);
        vector<float> q(static_cast<size_t>(B) * C);
        linear_fwd(gctx.data(), q_mlp1, q1.data(), B, false, true);
        linear_fwd(q1.data(), q_mlp2, q.data(), B, false, false);
        layer_norm_inplace(q.data(), q_nw.data(), q_nb.data(), B, C);

        // Action keys [B*HW, C + ACTION_FEATURE_DIM]
        const int M = B * HW;
        const int af_in_dim = C + ACTION_FEATURE_DIM;
        vector<float> ain(static_cast<size_t>(M) * af_in_dim);
        vector<float> legal(M, 0.0f);
        for (int bi = 0; bi < B; ++bi) {{
            const float* xb = s_act.data() + static_cast<size_t>(bi) * HW * C;
            const float* afb = batch_afs[bi].data();
            for (int i = 0; i < HW; ++i) {{
                float* dst = ain.data() + static_cast<size_t>(bi * HW + i) * af_in_dim;
                memcpy(dst, xb + i * C, sizeof(float) * C);
                for (int f = 0; f < ACTION_FEATURE_DIM; ++f) dst[C + f] = afb[f * HW + i];
                float ls = 0.0f;
                for (int f = 4; f < 9; ++f) ls += afb[f * HW + i];
                legal[bi * HW + i] = min(max(ls, 0.0f), 1.0f);
            }}
        }}
        vector<float> k1(static_cast<size_t>(M) * C);
        vector<float> k(static_cast<size_t>(M) * C);
        linear_fwd(ain.data(), k_mlp1, k1.data(), M, false, true);
        linear_fwd(k1.data(), k_mlp2, k.data(), M, false, false);

        // k_centered = k - legal_mean
        vector<float> k_cent(static_cast<size_t>(M) * C);
        for (int bi = 0; bi < B; ++bi) {{
            vector<float> lmean(C, 0.0f);
            float lcnt = 0.0f;
            for (int i = 0; i < HW; ++i) {{
                float lg = legal[bi * HW + i];
                lcnt += lg;
                if (lg > 0.0f) {{
                    const float* kp = k.data() + static_cast<size_t>(bi * HW + i) * C;
                    for (int c = 0; c < C; ++c) lmean[c] += kp[c] * lg;
                }}
            }}
            float inv_cnt = 1.0f / max(lcnt, 1.0f);
            for (int c = 0; c < C; ++c) lmean[c] *= inv_cnt;
            for (int i = 0; i < HW; ++i) {{
                const float* kp = k.data() + static_cast<size_t>(bi * HW + i) * C;
                float* cp = k_cent.data() + static_cast<size_t>(bi * HW + i) * C;
                for (int c = 0; c < C; ++c) cp[c] = kp[c] - lmean[c];
            }}
        }}
        vector<float> k_rel(static_cast<size_t>(M) * C);
        linear_fwd(k_cent.data(), rel_proj, k_rel.data(), M, false, false);
        for (size_t idx = 0; idx < k.size(); ++idx) k[idx] += k_rel[idx];
        layer_norm_inplace(k.data(), k_nw.data(), k_nb.data(), M, C);

        const float inv_sqrt_c = 1.0f / sqrtf(static_cast<float>(C));
        vector<float> logits(M);
        for (int bi = 0; bi < B; ++bi) {{
            const float* qb = q.data() + static_cast<size_t>(bi) * C;
            for (int i = 0; i < HW; ++i) {{
                const float* kp = k.data() + static_cast<size_t>(bi * HW + i) * C;
                float dot = 0.0f, res = 0.0f;
                for (int c = 0; c < C; ++c) {{
                    dot += kp[c] * qb[c];
                    res += kp[c] * readout_w[c];
                }}
                logits[bi * HW + i] = dot * inv_sqrt_c + res * readout_gain;
            }}
        }}
        return logits;
    }}

    vector<float> forward_value(
        const vector<vector<float>>& batch_planes,
        const vector<array<float, MAX_PLAYERS * 5>>& batch_cfs
    ) const {{
        const int B = static_cast<int>(batch_planes.size());
        const int C = v_ch;
        build_norm_and_typed(batch_planes, v_owner_emb, v_level_emb, v_pos_emb);
        run_stem_and_trunk(B, C, v_groups, v_cell_enc1, v_cell_enc2, v_trunk_wt, v_trunk_nw, v_trunk_nb, v_blocks, v_grid_attn);

        // Critic player encoder: [B * MAX_PLAYERS, 5] -> [B * MAX_PLAYERS, player_emb]
        vector<float> cf_flat(static_cast<size_t>(B) * MAX_PLAYERS * 5);
        for (int bi = 0; bi < B; ++bi) {{
            memcpy(cf_flat.data() + static_cast<size_t>(bi) * MAX_PLAYERS * 5, batch_cfs[bi].data(), sizeof(float) * MAX_PLAYERS * 5);
        }}
        vector<float> c_emb(static_cast<size_t>(B) * MAX_PLAYERS * player_emb);
        linear_fwd(cf_flat.data(), v_cplayer, c_emb.data(), B * MAX_PLAYERS, true, false);
        vector<float> c_feat(static_cast<size_t>(B) * C);
        linear_fwd(c_emb.data(), v_cenc, c_feat.data(), B, true, false);

        const int feat_dim = C * 3 + NUM_PLANES * 2;
        vector<float> feat(static_cast<size_t>(B) * feat_dim, 0.0f);
        for (int bi = 0; bi < B; ++bi) {{
            const float* xb = s_act.data() + static_cast<size_t>(bi) * HW * C;
            const float* xn = s_xnorm.data() + static_cast<size_t>(bi) * NUM_PLANES * HW;
            float* dst = feat.data() + static_cast<size_t>(bi) * feat_dim;
            float* avg_h = dst;
            float* max_h = dst + C;
            float* pmean = dst + 2 * C;
            float* pmax = dst + 2 * C + NUM_PLANES;
            float* cf_dst = dst + 2 * C + 2 * NUM_PLANES;
            memcpy(max_h, xb, sizeof(float) * C);
            for (int i = 0; i < HW; ++i) {{
                const float* p = xb + i * C;
                for (int c = 0; c < C; ++c) {{
                    avg_h[c] += p[c];
                    if (p[c] > max_h[c]) max_h[c] = p[c];
                }}
            }}
            for (int c = 0; c < C; ++c) avg_h[c] *= 0.01f;
            for (int p = 0; p < NUM_PLANES; ++p) {{
                const float* xp = xn + p * HW;
                float s = 0.0f, mx = xp[0];
                for (int i = 0; i < HW; ++i) {{
                    s += xp[i];
                    if (xp[i] > mx) mx = xp[i];
                }}
                pmean[p] = s * 0.01f;
                pmax[p] = mx;
            }}
            memcpy(cf_dst, c_feat.data() + static_cast<size_t>(bi) * C, sizeof(float) * C);
        }}
        vector<float> h1(static_cast<size_t>(B) * C * 2);
        vector<float> h2(static_cast<size_t>(B) * C * 2);
        linear_fwd(feat.data(), v_mlp1, h1.data(), B, true, false);
        linear_fwd(h1.data(), v_mlp2, h2.data(), B, true, false);
        vector<float> out(B);
        for (int bi = 0; bi < B; ++bi) {{
            const float* hp = h2.data() + static_cast<size_t>(bi) * C * 2;
            float dot = 0.0f;
            for (int c = 0; c < C * 2; ++c) dot += hp[c] * v_readout_w[c];
            out[bi] = dot * v_readout_gain;
        }}
        return out;
    }}
}};

struct SplitMix64 {{
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {{}}
    uint64_t next_u64() {{
        state += 0x9e3779b97f4a7c15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }}
    double next_f64() {{ return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0); }}
    double uniform(double lo, double hi) {{ return lo + (hi - lo) * next_f64(); }}
    double normal() {{
        double u1 = max(next_f64(), 1e-12);
        double u2 = next_f64();
        return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
    }}
}};

struct State {{
    int m = 0, u = 0, turn = 0;
    array<array<int, N>, N> values{{}};
    array<array<int, N>, N> owner{{}};
    array<array<int, N>, N> level{{}};
    array<pair<int, int>, MAX_PLAYERS> pos{{}};
}};

struct Particle {{
    double wa = 0.0, wb = 0.0, wc = 0.0, wd = 0.0, eps = 0.0;
}};

array<unsigned char, HW> connected_component_mask(const State& st, int player) {{
    array<unsigned char, HW> vis{{}};
    auto [sx, sy] = st.pos[player];
    if (sx < 0 || sx >= N || sy < 0 || sy >= N) return vis;
    queue<pair<int, int>> q;
    vis[sx * N + sy] = 1;
    q.push({{sx, sy}});
    constexpr int dx[4] = {{-1, 1, 0, 0}}, dy[4] = {{0, 0, -1, 1}};
    while (!q.empty()) {{
        auto [x, y] = q.front();
        q.pop();
        for (int d = 0; d < 4; ++d) {{
            int nx = x + dx[d], ny = y + dy[d];
            if (0 <= nx && nx < N && 0 <= ny && ny < N) {{
                int idx = nx * N + ny;
                if (!vis[idx] && st.owner[nx][ny] == player) {{
                    vis[idx] = 1;
                    q.push({{nx, ny}});
                }}
            }}
        }}
    }}
    return vis;
}}

array<unsigned char, HW> reach_mask(const State& st, int player) {{
    auto comp = connected_component_mask(st, player);
    array<unsigned char, HW> reach = comp;
    constexpr int dx[4] = {{-1, 1, 0, 0}}, dy[4] = {{0, 0, -1, 1}};
    for (int x = 0; x < N; ++x) {{
        for (int y = 0; y < N; ++y) {{
            if (!comp[x * N + y]) continue;
            for (int d = 0; d < 4; ++d) {{
                int nx = x + dx[d], ny = y + dy[d];
                if (0 <= nx && nx < N && 0 <= ny && ny < N) reach[nx * N + ny] = 1;
            }}
        }}
    }}
    for (int p = 0; p < st.m; ++p) {{
        if (p == player) continue;
        auto [px, py] = st.pos[p];
        if (0 <= px && px < N && 0 <= py && py < N) reach[px * N + py] = 0;
    }}
    return reach;
}}

vector<pair<int, int>> get_candidates(const State& st, int player) {{
    auto reach = reach_mask(st, player);
    vector<pair<int, int>> out;
    out.reserve(32);
    for (int x = 0; x < N; ++x)
        for (int y = 0; y < N; ++y)
            if (reach[x * N + y]) out.push_back({{x, y}});
    return out;
}}

struct CandSummary {{
    int nc = 0;
    int max_val[4] = {{-1, -1, -1, -1}};
    int type_cnt[5] = {{0, 0, 0, 0, 0}};
    int cand_type[HW];
    int cand_val[HW];
}};

CandSummary summarize_candidates(const State& st, int player, const vector<pair<int, int>>& cands) {{
    CandSummary cs;
    cs.nc = static_cast<int>(cands.size());
    for (int i = 0; i < cs.nc; ++i) {{
        auto [x, y] = cands[i];
        int o = st.owner[x][y], lv = st.level[x][y], val = st.values[x][y];
        int t = 4;
        if (o == -1) t = 0;
        else if (o == player) {{ if (lv < st.u) t = 1; }}
        else if (lv == 1) t = 2;
        else t = 3;
        cs.cand_type[i] = t;
        cs.cand_val[i] = val;
        if (t < 4) {{
            if (val > cs.max_val[t]) {{ cs.max_val[t] = val; cs.type_cnt[t] = 1; }}
            else if (val == cs.max_val[t]) cs.type_cnt[t] += 1;
        }} else {{
            cs.type_cnt[4] += 1;
        }}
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
                rng.uniform(0.3, 1.0), rng.uniform(0.3, 1.0),
                rng.uniform(0.3, 1.0), rng.uniform(0.3, 1.0),
                rng.uniform(0.1, 0.5),
            }});
        }}
        weights.assign(n, 1.0 / static_cast<double>(n));
    }}

    Particle mean() const {{
        Particle m{{0, 0, 0, 0, 0}};
        for (size_t i = 0; i < particles.size(); ++i) {{
            m.wa += weights[i] * particles[i].wa;
            m.wb += weights[i] * particles[i].wb;
            m.wc += weights[i] * particles[i].wc;
            m.wd += weights[i] * particles[i].wd;
            m.eps += weights[i] * particles[i].eps;
        }}
        return m;
    }}

    Particle stddev(const Particle& m) const {{
        Particle v{{0, 0, 0, 0, 0}};
        for (size_t i = 0; i < particles.size(); ++i) {{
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
        double s = 0.0;
        for (double w : weights) s += w * w;
        return s <= 0.0 ? 0.0 : 1.0 / s;
    }}

    void update(const State& st, int player, pair<int, int> observed) {{
        auto cands = get_candidates(st, player);
        auto it = find(cands.begin(), cands.end(), observed);
        if (it == cands.end() || cands.empty()) return;
        int obs_idx = static_cast<int>(it - cands.begin());
        CandSummary cs = summarize_candidates(st, player, cands);
        int obs_t = cs.cand_type[obs_idx];
        bool obs_can_win = (obs_t == 4) || (cs.cand_val[obs_idx] == cs.max_val[obs_t]);
        double inv_nc = 1.0 / static_cast<double>(cs.nc);
        vector<double> logs(particles.size());
        double max_log = -numeric_limits<double>::infinity();
        for (size_t i = 0; i < particles.size(); ++i) {{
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
                        for (int t = 0; t < 4; ++t) if (s[t] >= best_s - tol) best_cnt += cs.type_cnt[t];
                        prob += (1.0 - p.eps) / static_cast<double>(max(best_cnt, 1));
                    }}
                }}
            }}
            double lw = log(max(weights[i], 1e-300)) + log(max(prob, 1e-300));
            if (lw > max_log) max_log = lw;
            logs[i] = lw;
        }}
        double sum = 0.0;
        for (size_t i = 0; i < weights.size(); ++i) {{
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
        Particle m = mean(), s = stddev(m);
        vector<double> cum(n);
        partial_sum(weights.begin(), weights.end(), cum.begin());
        cum.back() = 1.0;
        double step = 1.0 / n, u = rng.next_f64() * step;
        double a = 0.98, h = sqrt(1.0 - a * a);
        int idx = 0;
        vector<Particle> next_p;
        next_p.reserve(n);
        for (int i = 0; i < n; ++i) {{
            double target = u + i * step;
            while (idx + 1 < n && cum[idx] < target) ++idx;
            const Particle& p = particles[idx];
            auto jitter = [&](double val, double mu, double sd, double lo, double hi) {{
                return min(max(a * val + (1.0 - a) * mu + h * sd * rng.normal(), lo), hi);
            }};
            next_p.push_back(Particle{{
                jitter(p.wa, m.wa, s.wa, 0.3, 1.0),
                jitter(p.wb, m.wb, s.wb, 0.3, 1.0),
                jitter(p.wc, m.wc, s.wc, 0.3, 1.0),
                jitter(p.wd, m.wd, s.wd, 0.3, 1.0),
                jitter(p.eps, m.eps, s.eps, 0.1, 0.5),
            }});
        }}
        particles = move(next_p);
        fill(weights.begin(), weights.end(), 1.0 / n);
    }}

    array<float, HW> predictive_distribution(const State& st, int player, int max_p = 0) const {{
        array<float, HW> dist{{}};
        auto cands = get_candidates(st, player);
        if (cands.empty()) return dist;
        CandSummary cs = summarize_candidates(st, player, cands);
        int n_total = static_cast<int>(particles.size());
        int stride = (max_p > 0 && max_p < n_total) ? max(1, n_total / max_p) : 1;
        double w_used = 0.0, eps_w_sum = 0.0;
        double type_bonus[5] = {{0, 0, 0, 0, 0}};
        for (int i = 0; i < n_total; i += stride) {{
            const Particle& p = particles[i];
            double w = weights[i];
            w_used += w;
            eps_w_sum += w * p.eps;
            double s[4] = {{
                cs.max_val[0] > 0 ? cs.max_val[0] * p.wa : -1.0,
                cs.max_val[1] > 0 ? cs.max_val[1] * p.wb : -1.0,
                cs.max_val[2] > 0 ? cs.max_val[2] * p.wc : -1.0,
                cs.max_val[3] > 0 ? cs.max_val[3] * p.wd : -1.0,
            }};
            double best_s = max(max(s[0], s[1]), max(s[2], s[3]));
            if (best_s < 0.0) {{
                type_bonus[4] += w * (1.0 - p.eps) / static_cast<double>(max(cs.type_cnt[4], 1));
            }} else {{
                double tol = 1e-9 * max(best_s, 1.0);
                int best_cnt = 0;
                for (int t = 0; t < 4; ++t) if (s[t] >= best_s - tol) best_cnt += cs.type_cnt[t];
                double bonus = w * (1.0 - p.eps) / static_cast<double>(max(best_cnt, 1));
                for (int t = 0; t < 4; ++t) if (s[t] >= best_s - tol) type_bonus[t] += bonus;
            }}
        }}
        double inv_w = w_used > 0.0 ? (1.0 / w_used) : 1.0;
        double base = eps_w_sum * inv_w / static_cast<double>(cs.nc);
        for (int t = 0; t < 5; ++t) type_bonus[t] *= inv_w;
        for (int i = 0; i < cs.nc; ++i) {{
            int t = cs.cand_type[i];
            double p = base;
            if (t == 4) p += type_bonus[4];
            else if (cs.cand_val[i] == cs.max_val[t]) p += type_bonus[t];
            dist[cands[i].first * N + cands[i].second] = static_cast<float>(p);
        }}
        return dist;
    }}
}};

array<float, MAX_PLAYERS> player_scores(const State& st) {{
    array<float, MAX_PLAYERS> scores{{}};
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            if (st.owner[i][j] >= 0) scores[st.owner[i][j]] += static_cast<float>(st.values[i][j] * st.level[i][j]);
    return scores;
}}

array<int, MAX_PLAYERS> player_id_map(const array<float, MAX_PLAYERS>& scores, int m) {{
    array<int, MAX_PLAYERS> mapped;
    mapped.fill(-1);
    mapped[0] = 0;
    vector<int> enemies;
    for (int p = 1; p < m; ++p) enemies.push_back(p);
    sort(enemies.begin(), enemies.end(), [&](int a, int b) {{
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    }});
    for (size_t rank = 0; rank < enemies.size(); ++rank) mapped[enemies[rank]] = static_cast<int>(rank + 1);
    return mapped;
}}

array<float, HW> dist_to_sources(const array<unsigned char, HW>& sources) {{
    constexpr int INF = 1000;
    array<int, HW> dist;
    dist.fill(INF);
    bool has_src = false;
    for (int i = 0; i < HW; ++i) if (sources[i]) {{ dist[i] = 0; has_src = true; }}
    array<float, HW> out;
    if (!has_src) {{ out.fill(1.0f); return out; }}
    for (int x = 0; x < N; ++x)
        for (int y = 0; y < N; ++y) {{
            int idx = x * N + y;
            if (x > 0) dist[idx] = min(dist[idx], dist[(x - 1) * N + y] + 1);
            if (y > 0) dist[idx] = min(dist[idx], dist[x * N + y - 1] + 1);
        }}
    for (int x = N - 1; x >= 0; --x)
        for (int y = N - 1; y >= 0; --y) {{
            int idx = x * N + y;
            if (x + 1 < N) dist[idx] = min(dist[idx], dist[(x + 1) * N + y] + 1);
            if (y + 1 < N) dist[idx] = min(dist[idx], dist[x * N + y + 1] + 1);
        }}
    for (int i = 0; i < HW; ++i) out[i] = dist[i] >= INF ? 1.0f : dist[i] / 18.0f;
    return out;
}}

pair<vector<float>, vector<float>> encode(
    const State& st,
    const vector<pair<int, int>>& candidates,
    const vector<ParticleFilterSmc>& pfilters,
    int pf_max_particles = 0,
    bool need_af = true
) {{
    vector<float> planes(NUM_PLANES * HW, 0.0f);
    auto at = [&](int pl, int x, int y) -> float& {{ return planes[(pl * N + x) * N + y]; }};
    float mean_values = 0.0f;
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) mean_values += st.values[i][j];
    mean_values = max(mean_values / static_cast<float>(HW), 1.0f);
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) at(0, i, j) = st.values[i][j] / mean_values;

    auto scores = player_scores(st);
    auto mapped = player_id_map(scores, st.m);
    for (int i = 0; i < N; ++i) {{
        for (int j = 0; j < N; ++j) {{
            int o = st.owner[i][j];
            int mo = o < 0 ? -1 : mapped[o];
            at(mo + 2, i, j) = 1.0f;
            int lv = st.level[i][j];
            if (1 <= lv && lv <= MAX_LEVEL) at(9 + lv, i, j) = 1.0f;
        }}
    }}
    for (int p = 0; p < st.m; ++p) {{
        int mp = mapped[p];
        auto [x, y] = st.pos[p];
        if (0 <= mp && mp < MAX_PLAYERS && 0 <= x && x < N && 0 <= y && y < N) at(15 + mp, x, y) = 1.0f;
    }}
    const float turn_rem = (100.0f - static_cast<float>(st.turn)) / 100.0f;
    const float m_norm = static_cast<float>(st.m) / MAX_PLAYERS;
    const float u_norm = static_cast<float>(st.u) / MAX_LEVEL;
    fill_n(&planes[23 * HW], HW, turn_rem);
    fill_n(&planes[PLANE_M * HW], HW, m_norm);
    fill_n(&planes[PLANE_U * HW], HW, u_norm);

    float player0_score = scores[0], max_ai_score = 0.0f;
    for (int p = 1; p < st.m; ++p) max_ai_score = max(max_ai_score, scores[p]);
    float total_capacity = 0.0f;
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) total_capacity += st.values[i][j] * max(st.u, 1);
    total_capacity = max(total_capacity, 1.0f);
    fill_n(&planes[PLANE_SCORE_RATIO * HW], HW, player0_score / max(max_ai_score, 1.0f));
    fill_n(&planes[PLANE_SCORE_DIFF * HW], HW, (player0_score - max_ai_score) / total_capacity);

    for (auto [x, y] : candidates) at(PLANE_LEGAL_MASK, x, y) = 1.0f;
    for (int p = 0; p < st.m; ++p) {{
        int mp = mapped[p];
        if (0 <= mp && mp < MAX_PLAYERS) {{
            fill_n(&planes[(PLANE_PLAYER_SCORE_START + mp) * HW], HW, scores[p] / total_capacity);
            int pstart = PLANE_ORACLE_PARAM_START + mp * ORACLE_PARAMS_PER_PLAYER;
            Particle par = p > 0 ? pfilters[p - 1].mean() : Particle{{}};
            float vals[5] = {{static_cast<float>(par.wa), static_cast<float>(par.wb),
                              static_cast<float>(par.wc), static_cast<float>(par.wd),
                              static_cast<float>(par.eps)}};
            for (int k = 0; k < 5; ++k) fill_n(&planes[(pstart + k) * HW], HW, vals[k]);
        }}
    }}

    vector<array<unsigned char, HW>> comp_masks, reach_masks;
    vector<array<float, HW>> next_planes;
    comp_masks.reserve(st.m); reach_masks.reserve(st.m); next_planes.reserve(st.m);
    for (int p = 0; p < st.m; ++p) {{
        comp_masks.push_back(connected_component_mask(st, p));
        reach_masks.push_back(reach_mask(st, p));
        if (p == 0) {{
            array<float, HW> own_next{{}};
            for (int idx = 0; idx < HW; ++idx) own_next[idx] = reach_masks.back()[idx] ? 1.0f : 0.0f;
            next_planes.push_back(own_next);
        }} else {{
            next_planes.push_back(pfilters[p - 1].predictive_distribution(st, p, pf_max_particles));
        }}
    }}
    for (int p = 0; p < st.m; ++p) {{
        int mp = mapped[p];
        if (mp < 0 || mp >= MAX_PLAYERS) continue;
        array<unsigned char, HW> owner_src{{}};
        for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) owner_src[i * N + j] = st.owner[i][j] == p;
        auto d_own = dist_to_sources(owner_src);
        auto d_cmp = dist_to_sources(comp_masks[p]);
        for (int idx = 0; idx < HW; ++idx) {{
            planes[(PLANE_COMP_START + mp) * HW + idx] = comp_masks[p][idx] ? 1.0f : 0.0f;
            planes[(PLANE_REACH_START + mp) * HW + idx] = reach_masks[p][idx] ? 1.0f : 0.0f;
            planes[(PLANE_NEXT_GREEDY_START + mp) * HW + idx] = next_planes[p][idx];
            planes[(PLANE_DIST_OWNER_START + mp) * HW + idx] = d_own[idx];
            planes[(PLANE_DIST_COMP_START + mp) * HW + idx] = d_cmp[idx];
        }}
    }}

    const float inv_span = 1.0f / static_cast<float>(N - 1);
    const float p0x = static_cast<float>(st.pos[0].first) * inv_span;
    const float p0y = static_cast<float>(st.pos[0].second) * inv_span;
    for (int i = 0; i < N; ++i) {{
        for (int j = 0; j < N; ++j) {{
            at(PLANE_DIST_CENTER, i, j) = (fabsf(i - 4.5f) + fabsf(j - 4.5f)) / 9.0f;
            at(PLANE_X_NORM, i, j) = static_cast<float>(i) * inv_span;
            at(PLANE_Y_NORM, i, j) = static_cast<float>(j) * inv_span;
        }}
    }}
    fill_n(&planes[PLANE_POS0_X_NORM * HW], HW, p0x);
    fill_n(&planes[PLANE_POS0_Y_NORM * HW], HW, p0y);

    const float level_cap = max(static_cast<float>(HW * max(st.u, 1)), 1.0f);
    for (int p = 0; p < st.m; ++p) {{
        int mp = mapped[p];
        if (mp < 0 || mp >= MAX_PLAYERS) continue;
        float ols = 0.0f, olvs = 0.0f, cls = 0.0f, clvs = 0.0f;
        for (int i = 0; i < N; ++i) {{
            for (int j = 0; j < N; ++j) {{
                float lv = static_cast<float>(st.level[i][j]);
                float lv_v = lv * static_cast<float>(st.values[i][j]);
                if (st.owner[i][j] == p) {{ ols += lv; olvs += lv_v; }}
                if (comp_masks[p][i * N + j]) {{ cls += lv; clvs += lv_v; }}
            }}
        }}
        int astart = PLANE_PLAYER_AGG_START + mp * PLAYER_AGG_FEATURES;
        fill_n(&planes[(astart + PLAYER_AGG_OWNER_LEVEL_SUM) * HW], HW, ols / level_cap);
        fill_n(&planes[(astart + PLAYER_AGG_OWNER_LEVEL_VALUE_SUM) * HW], HW, olvs / total_capacity);
        fill_n(&planes[(astart + PLAYER_AGG_COMP_LEVEL_SUM) * HW], HW, cls / level_cap);
        fill_n(&planes[(astart + PLAYER_AGG_COMP_LEVEL_VALUE_SUM) * HW], HW, clvs / total_capacity);
    }}

    if (!need_af) return {{move(planes), {{}}}};

    vector<float> af(ACTION_FEATURE_DIM * HW, 0.0f);
    int top1_p = 0;
    float second_ai = 0.0f;
    for (int p = 1; p < st.m; ++p) {{
        if (mapped[p] == 1) top1_p = p;
        else if (mapped[p] == 2) second_ai = scores[p];
    }}
    const float cur_off = log2f(1.0f + player0_score / max(max_ai_score, 1.0f));
    const float inv_u = 1.0f / static_cast<float>(max(st.u, 1));
    const float inv_4mean = 1.0f / (4.0f * mean_values);
    const auto [pos0_x, pos0_y] = st.pos[0];
    constexpr int dx[4] = {{-1, 1, 0, 0}}, dy[4] = {{0, 0, -1, 1}};
    for (auto [x, y] : candidates) {{
        int idx = x * N + y, o = st.owner[x][y], lv = st.level[x][y];
        float val = static_cast<float>(st.values[x][y]);
        float ds0 = 0.0f, dse = 0.0f, f_exp = 0.0f, f_upg = 0.0f, f_wst = 0.0f, f_cap = 0.0f, f_bnc = 0.0f;
        int nlv = lv;
        if (o == -1) {{ ds0 = val; f_exp = 1.0f; nlv = 1; }}
        else if (o == 0) {{ if (lv < st.u) {{ ds0 = val; f_upg = 1.0f; nlv = lv + 1; }} else f_wst = 1.0f; }}
        else if (lv == 1) {{ ds0 = val; dse = val; f_cap = 1.0f; nlv = 1; }}
        else {{ dse = val; f_bnc = 1.0f; nlv = lv - 1; }}
        bool is_t1 = top1_p > 0 && o == top1_p;
        float dt1 = is_t1 ? dse : 0.0f;
        float nmax = is_t1 ? max(max_ai_score - dt1, second_ai) : max_ai_score;
        float doff = log2f(1.0f + (player0_score + ds0) / max(nmax, 1.0f)) - cur_off;
        float p_none = 1.0f;
        for (int p = 1; p < st.m; ++p) p_none *= (1.0f - min(max(next_planes[p][idx], 0.0f), 1.0f));
        float p_any = 1.0f - p_none;
        float p_top1 = top1_p > 0 ? next_planes[top1_p][idx] : 0.0f;
        float adj_uv = 0.0f, adj_oc = 0.0f;
        for (int d = 0; d < 4; ++d) {{
            int nx = x + dx[d], ny = y + dy[d];
            if (0 <= nx && nx < N && 0 <= ny && ny < N) {{
                if (st.owner[nx][ny] == 0) adj_oc += 1.0f;
                else adj_uv += static_cast<float>(st.values[nx][ny]);
            }}
        }}
        float feats[ACTION_FEATURE_DIM] = {{
            doff, ds0 / total_capacity, dt1 / total_capacity, dse / total_capacity,
            f_exp, f_upg, f_wst, f_cap, f_bnc, static_cast<float>(nlv) * inv_u,
            p_any, p_top1, o != 0 ? p_any : 0.0f, o == 0 ? p_any : 0.0f,
            static_cast<float>(abs(x - pos0_x) + abs(y - pos0_y)) / 18.0f,
            adj_uv * inv_4mean, adj_oc * 0.25f,
        }};
        for (int f = 0; f < ACTION_FEATURE_DIM; ++f) af[f * HW + idx] = feats[f];
    }}
    return {{move(planes), move(af)}};
}}

array<float, MAX_PLAYERS * 5> build_critic_features(const State& st, const vector<ParticleFilterSmc>& pfilters) {{
    array<float, MAX_PLAYERS * 5> cf{{}};
    if constexpr (SEARCH_DIRECT_FINAL) return cf;
    auto scores = player_scores(st);
    auto mapped = player_id_map(scores, st.m);
    for (int p = 1; p < st.m; ++p) {{
        int mp = mapped[p];
        if (mp < 0 || mp >= MAX_PLAYERS) continue;
        Particle m = pfilters[p - 1].mean();
        cf[mp * 5 + 0] = static_cast<float>(m.wa);
        cf[mp * 5 + 1] = static_cast<float>(m.wb);
        cf[mp * 5 + 2] = static_cast<float>(m.wc);
        cf[mp * 5 + 3] = static_cast<float>(m.wd);
        cf[mp * 5 + 4] = static_cast<float>(m.eps);
    }}
    return cf;
}}

inline pair<int, int> d4_coord(int x, int y, int sym) {{
    if (sym & 4) swap(x, y);
    if (sym & 1) x = N - 1 - x;
    if (sym & 2) y = N - 1 - y;
    return {{x, y}};
}}

vector<float> apply_d4_spatial(const vector<float>& src, int C, int sym) {{
    if (sym == 0) return src;
    vector<float> dst(src.size());
    for (int r = 0; r < N; ++r) {{
        for (int c = 0; c < N; ++c) {{
            auto [nr, nc] = d4_coord(r, c, sym);
            int sidx = r * N + c, didx = nr * N + nc;
            for (int ch = 0; ch < C; ++ch) dst[ch * HW + didx] = src[ch * HW + sidx];
        }}
    }}
    return dst;
}}

vector<float> apply_d4_planes(const vector<float>& src, int sym, int p0x, int p0y) {{
    if (sym == 0) return src;
    vector<float> dst = apply_d4_spatial(src, NUM_PLANES, sym);
    auto [nx, ny] = d4_coord(p0x, p0y, sym);
    memcpy(&dst[PLANE_X_NORM * HW], &src[PLANE_X_NORM * HW], sizeof(float) * HW);
    memcpy(&dst[PLANE_Y_NORM * HW], &src[PLANE_Y_NORM * HW], sizeof(float) * HW);
    fill_n(&dst[PLANE_POS0_X_NORM * HW], HW, static_cast<float>(nx) / 9.0f);
    fill_n(&dst[PLANE_POS0_Y_NORM * HW], HW, static_cast<float>(ny) / 9.0f);
    return dst;
}}

vector<float> forward_policy_tta(
    const PurePolicyValueModel& model,
    const vector<float>& planes,
    const vector<float>& af,
    pair<int, int> pos0,
    int folds
) {{
    if (folds <= 1) return model.forward_policy({{planes}}, {{af}});
    static constexpr int kSyms2[2] = {{0, 3}};
    static constexpr int kSyms4[4] = {{0, 1, 2, 3}};
    static constexpr int kSyms8[8] = {{0, 1, 2, 3, 4, 5, 6, 7}};
    const int* syms = (folds == 2) ? kSyms2 : (folds == 4 ? kSyms4 : kSyms8);
    int f = (folds == 2) ? 2 : (folds == 4 ? 4 : 8);
    vector<vector<float>> ps, afs;
    ps.reserve(f); afs.reserve(f);
    for (int i = 0; i < f; ++i) {{
        ps.push_back(apply_d4_planes(planes, syms[i], pos0.first, pos0.second));
        afs.push_back(apply_d4_spatial(af, ACTION_FEATURE_DIM, syms[i]));
    }}
    vector<float> batch = model.forward_policy(ps, afs);
    vector<float> acc(HW, 0.0f);
    for (int i = 0; i < f; ++i) {{
        for (int r = 0; r < N; ++r) {{
            for (int c = 0; c < N; ++c) {{
                auto [nr, nc] = d4_coord(r, c, syms[i]);
                acc[r * N + c] += batch[i * HW + nr * N + nc];
            }}
        }}
    }}
    float inv_f = 1.0f / static_cast<float>(f);
    for (float& v : acc) v *= inv_f;
    return acc;
}}

vector<float> forward_value_tta(
    const PurePolicyValueModel& model,
    const vector<vector<float>>& planes_list,
    const vector<array<float, MAX_PLAYERS * 5>>& cf_list,
    const vector<pair<int, int>>& pos0_list,
    int folds
) {{
    if (folds <= 1) return model.forward_value(planes_list, cf_list);
    static constexpr int kSyms2[2] = {{0, 3}};
    static constexpr int kSyms4[4] = {{0, 1, 2, 3}};
    static constexpr int kSyms8[8] = {{0, 1, 2, 3, 4, 5, 6, 7}};
    const int* syms = (folds == 2) ? kSyms2 : (folds == 4 ? kSyms4 : kSyms8);
    int f = (folds == 2) ? 2 : (folds == 4 ? 4 : 8);
    size_t bn = planes_list.size();
    vector<vector<float>> all_p;
    vector<array<float, MAX_PLAYERS * 5>> all_c;
    all_p.reserve(bn * f); all_c.reserve(bn * f);
    for (int i = 0; i < f; ++i) {{
        for (size_t b = 0; b < bn; ++b) {{
            all_p.push_back(apply_d4_planes(planes_list[b], syms[i], pos0_list[b].first, pos0_list[b].second));
            all_c.push_back(cf_list[b]);
        }}
    }}
    vector<float> vals = model.forward_value(all_p, all_c);
    vector<float> out(bn, 0.0f);
    for (int i = 0; i < f; ++i)
        for (size_t b = 0; b < bn; ++b) out[b] += vals[i * bn + b];
    float inv_f = 1.0f / static_cast<float>(f);
    for (float& v : out) v *= inv_f;
    return out;
}}

double official_score_f64(const State& st) {{
    auto sc = player_scores(st);
    double s0 = sc[0], max_ai = 0.0;
    for (int p = 1; p < st.m; ++p) max_ai = max(max_ai, static_cast<double>(sc[p]));
    return 1e5 * log2(1.0 + s0 / max(max_ai, 1.0));
}}

State simulate_step(const State& st, const vector<pair<int, int>>& moves) {{
    State ns = st;
    ns.turn += 1;
    array<int, HW> mc{{}};
    for (int p = 0; p < st.m; ++p) mc[moves[p].first * N + moves[p].second] += 1;
    array<bool, MAX_PLAYERS> collected{{}};
    for (int p = 0; p < st.m; ++p) {{
        auto [x, y] = moves[p];
        if (mc[x * N + y] >= 2 && ns.owner[x][y] != p) collected[p] = true;
    }}
    for (int p = 0; p < st.m; ++p) {{
        if (collected[p]) continue;
        auto [x, y] = moves[p];
        int o = ns.owner[x][y];
        if (o == -1) {{ ns.owner[x][y] = p; ns.level[x][y] = 1; }}
        else if (o == p) {{ if (ns.level[x][y] < ns.u) ns.level[x][y] += 1; }}
        else {{
            ns.level[x][y] -= 1;
            if (ns.level[x][y] == 0) {{ ns.owner[x][y] = p; ns.level[x][y] = 1; }}
            else collected[p] = true;
        }}
    }}
    for (int p = 0; p < st.m; ++p) if (!collected[p]) ns.pos[p] = moves[p];
    return ns;
}}

pair<int, int> choose_action(
    const PurePolicyValueModel& model,
    const State& st,
    const vector<ParticleFilterSmc>& pfilters
) {{
    auto candidates = get_candidates(st, 0);
    if (candidates.empty()) return st.pos[0];
    if (candidates.size() == 1) return candidates[0];
    auto [input, af] = encode(st, candidates, pfilters);
    if constexpr (SEARCH_LOG_STATS) g_search_stats.policy_calls += SEARCH_POLICY_TTA;
    vector<float> logits = forward_policy_tta(model, input, af, st.pos[0], SEARCH_POLICY_TTA);

    vector<pair<float, pair<int, int>>> scored;
    scored.reserve(candidates.size());
    float max_logit = -numeric_limits<float>::infinity();
    for (auto xy : candidates) {{
        float l = logits[xy.first * N + xy.second] / static_cast<float>(SEARCH_POLICY_TEMP);
        if (l > max_logit) max_logit = l;
        scored.push_back({{l, xy}});
    }}
    sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {{ return a.first > b.first; }});
    double sum_exp = 0.0;
    for (const auto& [l, _] : scored) sum_exp += exp(static_cast<double>(l - max_logit));
    double top1_prob = exp(static_cast<double>(scored[0].first - max_logit)) / sum_exp;

    int eff_top_k = SEARCH_TOP_K;
    int eff_num_samples = max(SEARCH_NUM_SAMPLES, 1);
    double eff_policy_weight = SEARCH_POLICY_WEIGHT;
    double eff_skip_prob = SEARCH_SKIP_PROB;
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
    double remaining_ms = static_cast<double>(SEARCH_TIME_LIMIT_MS) - static_cast<double>(elapsed_ms);
    double search_budget_ms = remaining_ms - static_cast<double>(remaining_turns) * SEARCH_RESERVE_MS_PER_TURN;
    if (eff_top_k <= 1 || top1_prob >= eff_skip_prob) return scored[0].second;
    if (search_budget_ms <= 0.0) {{
        if constexpr (SEARCH_LOG_STATS) g_search_stats.time_skip_turns += 1;
        return scored[0].second;
    }}
    double ms_per_turn = search_budget_ms / static_cast<double>(remaining_turns);
    int active_top_k = eff_top_k;
    int active_samples = eff_num_samples;
    if (ms_per_turn < SEARCH_MIN_MS_1STEP) {{
        if constexpr (SEARCH_LOG_STATS) g_search_stats.time_skip_turns += 1;
        return scored[0].second;
    }} else if (ms_per_turn < SEARCH_MIN_MS_THROTTLE) {{
        if constexpr (SEARCH_LOG_STATS) g_search_stats.time_throttle_turns += 1;
        active_top_k = min(active_top_k, 3);
        active_samples = min(active_samples, 3);
    }}

    vector<array<float, HW>> enemy_dists(st.m);
    vector<vector<pair<float, pair<int, int>>>> enemy_top(st.m);
    for (int p = 1; p < st.m; ++p) {{
        enemy_dists[p] = pfilters[p - 1].predictive_distribution(st, p);
        for (auto xy : get_candidates(st, p)) enemy_top[p].push_back({{enemy_dists[p][xy.first * N + xy.second], xy}});
        sort(enemy_top[p].begin(), enemy_top[p].end(), [](const auto& a, const auto& b) {{ return a.first > b.first; }});
    }}

    vector<vector<pair<int, int>>> unique_enemy_samples;
    vector<double> sample_weights;
    vector<pair<int, int>> map_moves(st.m);
    double map_log_prob = 0.0;
    for (int p = 1; p < st.m; ++p) {{
        if (enemy_top[p].empty()) map_moves[p] = st.pos[p];
        else {{
            map_moves[p] = enemy_top[p][0].second;
            map_log_prob += log(max(static_cast<double>(enemy_top[p][0].first), 1e-6));
        }}
    }}
    unique_enemy_samples.push_back(map_moves);
    sample_weights.push_back(exp(map_log_prob));
    if (active_samples > 1) {{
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
        sort(devs.begin(), devs.end(), [](const Dev& a, const Dev& b) {{ return a.ratio > b.ratio; }});
        int take = min(static_cast<int>(devs.size()), active_samples - 1);
        for (int i = 0; i < take; ++i) {{
            auto alt = map_moves;
            alt[devs[i].p] = enemy_top[devs[i].p][devs[i].r].second;
            unique_enemy_samples.push_back(move(alt));
            sample_weights.push_back(exp(map_log_prob) * devs[i].ratio);
        }}
    }}
    double total_sw = 0.0;
    for (double w : sample_weights) total_sw += w;
    if (total_sw <= 0.0) total_sw = 1.0;

    if (st.turn == T - 1) {{
        int best_ci = 0;
        double best_sc = -numeric_limits<double>::infinity();
        for (int ci = 0; ci < static_cast<int>(scored.size()); ++ci) {{
            double sc_sum = 0.0;
            for (size_t u = 0; u < unique_enemy_samples.size(); ++u) {{
                auto mv = unique_enemy_samples[u];
                mv[0] = scored[ci].second;
                sc_sum += sample_weights[u] * official_score_f64(simulate_step(st, mv));
            }}
            if (sc_sum > best_sc) {{ best_sc = sc_sum; best_ci = ci; }}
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
    vector<vector<float>> batch_planes;
    vector<array<float, MAX_PLAYERS * 5>> batch_cf;
    vector<pair<int, int>> batch_pos0;
    struct EvalMeta {{ int ai; double imm; double weight; }};
    vector<EvalMeta> eval_meta;
    vector<double> action_q_sum(top_actions.size(), 0.0);
    for (int ai = 0; ai < static_cast<int>(top_actions.size()); ++ai) {{
        for (size_t u = 0; u < unique_enemy_samples.size(); ++u) {{
            auto mv = unique_enemy_samples[u];
            double w = sample_weights[u];
            mv[0] = top_actions[ai].second;
            State ns = simulate_step(st, mv);
            if (ns.turn >= 100) {{
                action_q_sum[ai] += w * (SEARCH_DIRECT_FINAL
                    ? (official_score_f64(ns) / 100000.0)
                    : ((official_score_f64(ns) - cur_score) / (100000.0 * SEARCH_REWARD_STD)));
            }} else {{
                double imm = SEARCH_DIRECT_FINAL ? 0.0 : (official_score_f64(ns) - cur_score) / (100000.0 * SEARCH_REWARD_STD);
                auto [npl, _naf] = encode(ns, get_candidates(ns, 0), pfilters, SEARCH_CHILD_PF, false);
                batch_planes.push_back(move(npl));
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
        vector<float> vals = forward_value_tta(model, batch_planes, batch_cf, batch_pos0, SEARCH_VALUE_TTA);
        for (size_t idx = 0; idx < eval_meta.size(); ++idx) {{
            int ai = eval_meta[idx].ai;
            double imm = eval_meta[idx].imm, w = eval_meta[idx].weight;
            action_q_sum[ai] += w * (SEARCH_DIRECT_FINAL
                ? static_cast<double>(vals[idx])
                : (imm + SEARCH_GAMMA * static_cast<double>(vals[idx])));
        }}
    }}

    vector<pair<double, int>> ranked_actions;
    ranked_actions.reserve(top_actions.size());
    for (int ai = 0; ai < static_cast<int>(top_actions.size()); ++ai) {{
        double q_mean = action_q_sum[ai] / total_sw;
        double log_pi = static_cast<double>(top_actions[ai].first - max_logit) - log(sum_exp);
        ranked_actions.push_back({{q_mean + eff_policy_weight * log_pi, ai}});
    }}
    sort(ranked_actions.begin(), ranked_actions.end(), [](const auto& a, const auto& b) {{ return a.first > b.first; }});

    if (eff_two_step_gap > 0.0 && ranked_actions.size() >= 2
        && (ranked_actions[0].first - ranked_actions[1].first) < eff_two_step_gap
        && ms_per_turn > SEARCH_MIN_MS_2STEP && st.turn <= 98 && !SEARCH_DIRECT_FINAL) {{
        int k2 = min(static_cast<int>(ranked_actions.size()), max(2, eff_two_step_k));
        if (ms_per_turn < SEARCH_MIN_MS_THROTTLE * 1.2) k2 = 2;
        if constexpr (SEARCH_LOG_STATS) {{
            g_search_stats.two_step_turns += 1;
            g_search_stats.policy_calls += k2;
        }}
        vector<int> ais(k2);
        vector<State> s1_states;
        vector<vector<pair<int, int>>> s1_cands;
        vector<vector<float>> p1_planes, p1_afs;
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
        vector<float> l1 = model.forward_policy(p1_planes, p1_afs);
        vector<State> s2_states;
        vector<vector<float>> p2_planes;
        vector<array<float, MAX_PLAYERS * 5>> p2_cfs;
        vector<pair<int, int>> p2_pos0;
        vector<double> q2_base(k2, 0.0);
        vector<int> eval2_j;
        for (int j = 0; j < k2; ++j) {{
            const State& ns1 = s1_states[j];
            pair<int, int> best_mv2 = ns1.pos[0];
            float best_l = -numeric_limits<float>::infinity();
            for (auto xy : s1_cands[j]) {{
                float lv = l1[j * HW + xy.first * N + xy.second];
                if (lv > best_l) {{ best_l = lv; best_mv2 = xy; }}
            }}
            vector<pair<int, int>> mv2(ns1.m);
            mv2[0] = best_mv2;
            for (int p = 1; p < ns1.m; ++p) {{
                auto ed = pfilters[p - 1].predictive_distribution(ns1, p, SEARCH_CHILD_PF);
                pair<int, int> bm = ns1.pos[p];
                float bp = -1.0f;
                for (auto xy : get_candidates(ns1, p)) {{
                    float pr = ed[xy.first * N + xy.second];
                    if (pr > bp) {{ bp = pr; bm = xy; }}
                }}
                mv2[p] = bm;
            }}
            State ns2 = simulate_step(ns1, mv2);
            double imm2 = (official_score_f64(ns2) - official_score_f64(ns1)) / (100000.0 * SEARCH_REWARD_STD);
            q2_base[j] = imm1s[j] + SEARCH_GAMMA * imm2;
            if (ns2.turn < 100) {{
                auto [pl2, _af2] = encode(ns2, get_candidates(ns2, 0), pfilters, SEARCH_CHILD_PF, false);
                p2_planes.push_back(move(pl2));
                p2_cfs.push_back(build_critic_features(ns2, pfilters));
                p2_pos0.push_back(ns2.pos[0]);
                eval2_j.push_back(j);
            }}
            s2_states.push_back(move(ns2));
        }}
        vector<double> q2_full = q2_base;
        if (!p2_planes.empty()) {{
            if constexpr (SEARCH_LOG_STATS) g_search_stats.value_calls += static_cast<int>(p2_planes.size()) * SEARCH_VALUE_TTA;
            vector<float> v2 = forward_value_tta(model, p2_planes, p2_cfs, p2_pos0, SEARCH_VALUE_TTA);
            for (size_t idx = 0; idx < eval2_j.size(); ++idx) {{
                q2_full[eval2_j[idx]] += SEARCH_GAMMA * SEARCH_GAMMA * static_cast<double>(v2[idx]);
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
        sort(ranked2.begin(), ranked2.end(), [](const auto& a, const auto& b) {{ return a.first > b.first; }});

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
            vector<vector<float>> p2p_planes, p2p_afs;
            for (int r = 0; r < 2; ++r) {{
                const State& ns2 = s2_states[pair_js[r]];
                auto c2 = get_candidates(ns2, 0);
                auto [pl2, af2] = encode(ns2, c2, pfilters, SEARCH_CHILD_PF, true);
                s2_cands.push_back(move(c2));
                p2p_planes.push_back(move(pl2));
                p2p_afs.push_back(move(af2));
            }}
            vector<float> l2 = model.forward_policy(p2p_planes, p2p_afs);
            vector<vector<float>> p3_planes;
            vector<array<float, MAX_PLAYERS * 5>> p3_cfs;
            vector<pair<int, int>> p3_pos0;
            vector<double> q3_val(2, 0.0);
            vector<int> eval3_r;
            for (int r = 0; r < 2; ++r) {{
                int j = pair_js[r];
                const State& ns2 = s2_states[j];
                pair<int, int> best_mv3 = ns2.pos[0];
                float best_l = -numeric_limits<float>::infinity();
                for (auto xy : s2_cands[r]) {{
                    float lv = l2[r * HW + xy.first * N + xy.second];
                    if (lv > best_l) {{ best_l = lv; best_mv3 = xy; }}
                }}
                vector<pair<int, int>> mv3(ns2.m);
                mv3[0] = best_mv3;
                for (int p = 1; p < ns2.m; ++p) {{
                    auto ed = pfilters[p - 1].predictive_distribution(ns2, p, SEARCH_CHILD_PF);
                    pair<int, int> bm = ns2.pos[p];
                    float bp = -1.0f;
                    for (auto xy : get_candidates(ns2, p)) {{
                        float pr = ed[xy.first * N + xy.second];
                        if (pr > bp) {{ bp = pr; bm = xy; }}
                    }}
                    mv3[p] = bm;
                }}
                State ns3 = simulate_step(ns2, mv3);
                double imm3 = (official_score_f64(ns3) - official_score_f64(ns2)) / (100000.0 * SEARCH_REWARD_STD);
                q3_val[r] = q2_base[j] + SEARCH_GAMMA * SEARCH_GAMMA * imm3;
                if (ns3.turn < 100) {{
                    auto [pl3, _af3] = encode(ns3, get_candidates(ns3, 0), pfilters, SEARCH_CHILD_PF, false);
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
                vector<float> v3 = forward_value_tta(model, p3_planes, p3_cfs, p3_pos0, SEARCH_VALUE_TTA);
                for (size_t idx = 0; idx < eval3_r.size(); ++idx) {{
                    int r = eval3_r[idx];
                    q3_val[r] += SEARCH_GAMMA * SEARCH_GAMMA * SEARCH_GAMMA * static_cast<double>(v3[idx]);
                }}
            }}
            double f0 = 0.5 * ranked2[0].first + 0.5 * (q3_val[0] + eff_policy_weight * (static_cast<double>(top_actions[ais[j0]].first - max_logit) - log(sum_exp)));
            double f1 = 0.5 * ranked2[1].first + 0.5 * (q3_val[1] + eff_policy_weight * (static_cast<double>(top_actions[ais[j1]].first - max_logit) - log(sum_exp)));
            return (f1 > f0) ? top_actions[ais[j1]].second : top_actions[ais[j0]].second;
        }}
        return top_actions[ais[ranked2[0].second]].second;
    }}
    return top_actions[ranked_actions[0].second].second;
}}

}}  // namespace

int main() {{
    g_start_time = chrono::steady_clock::now();
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    State st;
    int input_n = 0;
    cin >> input_n >> st.m >> st.turn >> st.u;
    st.turn = 0;
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) cin >> st.values[i][j];
    for (int i = 0; i < N; ++i) {{
        for (int j = 0; j < N; ++j) {{
            st.owner[i][j] = -1;
            st.level[i][j] = 0;
        }}
    }}
    for (int p = 0; p < st.m; ++p) {{
        int sx = 0, sy = 0;
        cin >> sx >> sy;
        st.pos[p] = {{sx, sy}};
        st.owner[sx][sy] = p;
        st.level[sx][sy] = 1;
    }}

    vector<ParticleFilterSmc> pfilters;
    for (int p = 1; p < st.m; ++p) pfilters.emplace_back(PF_PARTICLES, 0xa0761d6478bd642fULL ^ (static_cast<uint64_t>(p) << 32));
    PurePolicyValueModel model(decode_base91(kEncodedModel));

    for (int turn = 0; turn < T; ++turn) {{
        st.turn = turn;
        State prev = st;
        auto [ax, ay] = choose_action(model, st, pfilters);
        cout << ax << ' ' << ay << '\\n' << flush;

        vector<pair<int, int>> selected(st.m);
        for (int p = 0; p < st.m; ++p) cin >> selected[p].first >> selected[p].second;
        for (int p = 0; p < st.m; ++p) cin >> st.pos[p].first >> st.pos[p].second;
        for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) cin >> st.owner[i][j];
        for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) cin >> st.level[i][j];
        for (int p = 1; p < st.m; ++p) pfilters[p - 1].update(prev, p, selected[p]);
    }}
    if constexpr (SEARCH_LOG_STATS) {{
        cerr << "SEARCH_STATS"
             << " m=" << st.m << " u=" << st.u
             << " policy_calls=" << g_search_stats.policy_calls
             << " value_calls=" << g_search_stats.value_calls
             << " search_turns=" << g_search_stats.search_turns
             << " one_step=" << g_search_stats.one_step_turns
             << " two_step=" << g_search_stats.two_step_turns
             << " three_step=" << g_search_stats.three_step_turns
             << " time_skip=" << g_search_stats.time_skip_turns
             << " time_throttle=" << g_search_stats.time_throttle_turns
             << " total_cands=" << g_search_stats.total_candidates
             << " total_samples=" << g_search_stats.total_samples
             << " elapsed_ms="
             << chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - g_start_time).count()
             << '\\n';
    }}
    return 0;
}}
""")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pf-particles", type=int, default=512)
    parser.add_argument("--child-pf-particles", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--num-samples", type=int, default=3)
    parser.add_argument("--policy-weight", type=float, default=0.15)
    parser.add_argument("--skip-prob", type=float, default=0.80)
    parser.add_argument("--time-limit-ms", type=int, default=1770)
    parser.add_argument("--two-step-tie-gap", type=float, default=0.14)
    parser.add_argument("--two-step-k", type=int, default=2)
    parser.add_argument("--two-step-weight", type=float, default=0.50)
    parser.add_argument("--three-step-tie-gap", type=float, default=0.0)
    parser.add_argument("--q8-heads", action="store_true")
    parser.add_argument("--q8-attn", action="store_true")
    parser.add_argument("--policy-tta", type=int, default=1, choices=[1, 2, 4, 8])
    parser.add_argument("--value-tta", type=int, default=1, choices=[1, 2])
    parser.add_argument("--policy-temp", type=float, default=1.5)
    parser.add_argument("--adaptive-mu", action="store_true")
    parser.add_argument(
        "--adaptive-mu-mode",
        choices=["off", "both", "m6_only", "u1m4_only"],
        default=None,
    )
    parser.add_argument("--search-stats", action="store_true")
    parser.add_argument("--reserve-ms-per-turn", type=float, default=2.7)
    parser.add_argument("--min-ms-per-turn-1step", type=float, default=1.5)
    parser.add_argument("--min-ms-per-turn-throttle", type=float, default=3.75)
    parser.add_argument("--min-ms-per-turn-2step", type=float, default=2.7)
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
    cpp = render_pure_cpp_search(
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
        reserve_ms_per_turn=args.reserve_ms_per_turn,
        min_ms_per_turn_1step=args.min_ms_per_turn_1step,
        min_ms_per_turn_throttle=args.min_ms_per_turn_throttle,
        min_ms_per_turn_2step=args.min_ms_per_turn_2step,
    )
    args.output.write_text(cpp)
    print(f"direct_final_score={direct_final}")
    print(f"q4_pv_packed_bytes={len(packed)}")
    print(f"cpp_bytes={len(cpp.encode('utf-8'))} ({len(cpp.encode('utf-8')) / 1024:.1f} KiB)")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
