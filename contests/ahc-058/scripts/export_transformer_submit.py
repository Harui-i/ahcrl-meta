"""AHC058 11-token Transformer policy をスタンドアロン C++20 提出コードへ変換する。"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import torch

from ahcrl.contests.ahc058.encoder import (
    FEATURES_PER_MACHINE,
    GLOBAL_FEATURES,
    LEVELS,
)
from ahcrl.contests.ahc058.model import PPOModel

ROOT = Path(__file__).resolve().parents[3]
MAX_SUBMIT_BYTES = 512 * 1024
ALPHABET = (
    'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$%&()*+,./:;<=>?@[]^_`{|}~"'
)
MACHINE_FEATURE_DIM = LEVELS * FEATURES_PER_MACHINE


def expected_tensors(channels: int, blocks: int) -> tuple[tuple[str, tuple[int, ...]], ...]:
    ffn = channels * 2
    tensors: list[tuple[str, tuple[int, ...]]] = [
        ("policy.trunk.machine_embed.weight", (channels, MACHINE_FEATURE_DIM)),
        ("policy.trunk.machine_embed.bias", (channels,)),
        ("policy.trunk.global_embed.weight", (channels, GLOBAL_FEATURES)),
        ("policy.trunk.global_embed.bias", (channels,)),
    ]
    for block in range(blocks):
        prefix = f"policy.trunk.blocks.{block}"
        tensors.extend(
            (
                (f"{prefix}.attn_norm.weight", (channels,)),
                (f"{prefix}.attn.qkv_proj.weight", (channels * 3, channels)),
                (f"{prefix}.attn.out_proj.weight", (channels, channels)),
                (f"{prefix}.ffn_norm.weight", (channels,)),
                (f"{prefix}.ffn.gate_up.weight", (ffn * 2, channels)),
                (f"{prefix}.ffn.down.weight", (channels, ffn)),
            )
        )
    tensors.extend(
        (
            ("policy.trunk.final_norm.weight", (channels,)),
            ("policy.machine_head.weight", (LEVELS, channels)),
            ("policy.machine_head.output_gain", ()),
            ("policy.noop_head.weight", (1, channels)),
            ("policy.noop_head.output_gain", ()),
        )
    )
    return tuple(tensors)


def base91(data: bytes) -> str:
    result: list[str] = []
    queue = bits = 0
    for byte in data:
        queue |= byte << bits
        bits += 8
        if bits > 13:
            value = queue & 8191
            if value > 88:
                queue >>= 13
                bits -= 13
            else:
                value = queue & 16383
                queue >>= 14
                bits -= 14
            result.extend((ALPHABET[value % 91], ALPHABET[value // 91]))
    if bits:
        result.append(ALPHABET[queue % 91])
        if bits > 7 or queue > 90:
            result.append(ALPHABET[queue // 91])
    return "".join(result)


def chunks(value: str) -> str:
    result = []
    for start in range(0, len(value), 120):
        chunk = (
            value[start : start + 120]
            .replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("??", "?\\?")
        )
        result.append(f'    "{chunk}"')
    return "\n".join(result)


def pack_state(state: dict[str, Any], channels: int, blocks: int, *, quant: str) -> bytes:
    tensors = expected_tensors(channels, blocks)
    packed = bytearray(b"A058TF\x01") + struct.pack("<H", len(tensors))
    for name, shape in tensors:
        tensor = state.get(name)
        expected_count = 1
        for dimension in shape:
            expected_count *= dimension
        if not isinstance(tensor, torch.Tensor) or tensor.numel() != expected_count:
            raise ValueError(f"checkpoint tensor mismatch: {name}")
        values = tensor.float().contiguous().reshape(-1)
        count = values.numel()
        if quant == "fp32" or len(shape) <= 1:
            packed += b"\x02" + struct.pack("<I", count)
            packed += values.to(torch.float32).numpy().tobytes()
            continue
        if quant == "fp16" or count < 512:
            packed += b"\x01" + struct.pack("<I", count)
            packed += values.to(torch.float16).numpy().tobytes()
            continue
        if quant == "q8":
            packed += b"\x03" + struct.pack("<I", count)
            codes, scales = bytearray(), bytearray()
            for start in range(0, count, 128):
                group = values[start : start + 128]
                scale = float(group.abs().max()) / 127.0 or 1.0
                scales += struct.pack("<e", scale)
                quantized = torch.clamp(torch.round(group / scale), -127, 127).to(torch.int8)
                codes += quantized.numpy().tobytes()
            packed += codes + scales
            continue
        if quant == "q4":
            packed += b"\x00" + struct.pack("<I", count)
            codes, scales = bytearray(), bytearray()
            for start in range(0, count, 128):
                group = values[start : start + 128]
                scale = float(group.abs().max()) / 7.0 or 1.0
                scales += struct.pack("<e", scale)
                quantized = torch.clamp(torch.round(group / scale), -8, 7).to(torch.int8)
                for index in range(0, quantized.numel(), 2):
                    lo = int(quantized[index]) & 15
                    hi = int(quantized[index + 1]) & 15 if index + 1 < quantized.numel() else 0
                    codes.append(lo | (hi << 4))
            packed += codes + scales
            continue
        raise ValueError(f"unsupported quant mode: {quant}")
    return bytes(packed)


CPP = r"""#if defined(__GNUC__) && defined(__x86_64__) && !defined(__clang__)
#pragma GCC optimize("O3")
#pragma GCC target("avx2,fma")
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

namespace {
using u128 = unsigned __int128;
constexpr int LEVELS = 4;
constexpr int MACHINES = 10;
constexpr int UPGRADE_ACTIONS = LEVELS * MACHINES;
constexpr int ACTION_COUNT = UPGRADE_ACTIONS + 1;
constexpr int NOOP = UPGRADE_ACTIONS;
constexpr int FEATURE_COUNT = 16;
constexpr int MACHINE_FEATURE_DIM = LEVELS * FEATURE_COUNT;
constexpr int GLOBAL_FEATURES = 7;
constexpr int OBS_SIZE = LEVELS * MACHINES * FEATURE_COUNT + GLOBAL_FEATURES;
constexpr int TOKENS = MACHINES + 1;
constexpr int CHANNELS = @CHANNELS@;
constexpr int BLOCKS = @BLOCKS@;
constexpr int HEADS = @HEADS@;
constexpr int HEAD_DIM = CHANNELS / HEADS;
constexpr int FFN_DIM = CHANNELS * 2;
constexpr int TENSOR_COUNT = @TENSOR_COUNT@;
constexpr int SAMPLES = @SAMPLES@;
constexpr double TEMP = @TEMP@;
constexpr int TIME_LIMIT_MS = @TIME_LIMIT_MS@;
constexpr float RMS_EPS = 1.1920928955078125e-7f;

const string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$%&()*+,./:;<=>?@[]^_`{|}~\"";
const string packed_data =
@DATA@
;

vector<unsigned char> decode(const string& s) {
    array<int, 256> d;
    d.fill(-1);
    for (int i = 0; i < 91; i++) d[(unsigned char)alphabet[i]] = i;
    vector<unsigned char> o;
    o.reserve(s.size() * 13 / 16 + 16);
    int v = -1, b = 0;
    unsigned q = 0;
    for (unsigned char c : s) {
        int x = d[c];
        if (x < 0) continue;
        if (v < 0) v = x;
        else {
            v += x * 91;
            q |= (unsigned)v << b;
            b += (v & 8191) > 88 ? 13 : 14;
            while (b >= 8) {
                o.push_back(q & 255);
                q >>= 8;
                b -= 8;
            }
            v = -1;
        }
    }
    if (v >= 0) o.push_back((q | (v << b)) & 255);
    return o;
}

float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31;
    uint32_t m = h & 1023;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while ((m & 1024) == 0) { m <<= 1; e--; }
            m &= 1023;
            f = s | ((e + 127 - 15) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float out;
    __builtin_memcpy(&out, &f, 4);
    return out;
}

struct Reader {
    const vector<unsigned char>& d;
    size_t p = 0;
    explicit Reader(const vector<unsigned char>& x) : d(x) {
        const char m[] = "A058TF";
        for (int i = 0; i < 6; i++)
            if (d.at(p++) != (unsigned char)m[i]) throw runtime_error("bad magic");
        if (d.at(p++) != 1) throw runtime_error("bad version");
        if (u16() != TENSOR_COUNT) throw runtime_error("bad tensor count");
    }
    uint16_t u16() {
        uint16_t x = d.at(p) | (uint16_t(d.at(p + 1)) << 8);
        p += 2;
        return x;
    }
    uint32_t u32() {
        uint32_t x = 0;
        for (int i = 0; i < 4; i++) x |= uint32_t(d.at(p++)) << (8 * i);
        return x;
    }
    float half() { return fp16_to_f32(u16()); }
    float f32() {
        uint32_t x = u32();
        float out;
        __builtin_memcpy(&out, &x, 4);
        return out;
    }
    vector<float> take(uint32_t want) {
        int mode = d.at(p++);
        uint32_t n = u32();
        if (n != want) throw runtime_error("bad shape");
        vector<float> v(n);
        if (mode == 2) {
            for (uint32_t i = 0; i < n; i++) v[i] = f32();
        } else if (mode == 1) {
            for (uint32_t i = 0; i < n; i++) v[i] = half();
        } else if (mode == 3) {
            size_t ss = (n + 127) / 128, at = p;
            p += n;
            vector<float> scale(ss);
            for (auto& x : scale) x = half();
            for (uint32_t i = 0; i < n; i++) {
                int8_t q = static_cast<int8_t>(d[at + i]);
                v[i] = q * scale[i / 128];
            }
        } else if (mode == 0) {
            size_t cs = (n + 1) / 2, ss = (n + 127) / 128, at = p;
            p += cs;
            vector<float> scale(ss);
            for (auto& x : scale) x = half();
            for (uint32_t i = 0; i < n; i++) {
                int q = (d[at + i / 2] >> (4 * (i & 1))) & 15;
                if (q >= 8) q -= 16;
                v[i] = q * scale[i / 128];
            }
        } else {
            throw runtime_error("bad mode");
        }
        return v;
    }
};

inline float silu(float x) {
    return x / (1.0f + expf(-x));
}

template <int IN_DIM, int OUT_DIM>
inline void linear_no_bias(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y) {
    for (int o = 0; o < OUT_DIM; o++) {
        const float* __restrict__ row = w + o * IN_DIM;
        if constexpr (IN_DIM % 8 == 0) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (int i = 0; i < IN_DIM; i += 8) {
                a0 += row[i] * x[i];
                a1 += row[i + 1] * x[i + 1];
                a2 += row[i + 2] * x[i + 2];
                a3 += row[i + 3] * x[i + 3];
                a4 += row[i + 4] * x[i + 4];
                a5 += row[i + 5] * x[i + 5];
                a6 += row[i + 6] * x[i + 6];
                a7 += row[i + 7] * x[i + 7];
            }
            y[o] = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
        } else {
            float acc = 0.0f;
            for (int i = 0; i < IN_DIM; i++) acc += row[i] * x[i];
            y[o] = acc;
        }
    }
}

template <int IN_DIM, int OUT_DIM>
inline void linear_bias(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y
) {
    for (int o = 0; o < OUT_DIM; o++) {
        const float* __restrict__ row = w + o * IN_DIM;
        if constexpr (IN_DIM % 8 == 0) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (int i = 0; i < IN_DIM; i += 8) {
                a0 += row[i] * x[i];
                a1 += row[i + 1] * x[i + 1];
                a2 += row[i + 2] * x[i + 2];
                a3 += row[i + 3] * x[i + 3];
                a4 += row[i + 4] * x[i + 4];
                a5 += row[i + 5] * x[i + 5];
                a6 += row[i + 6] * x[i + 6];
                a7 += row[i + 7] * x[i + 7];
            }
            y[o] = b[o] + (((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7)));
        } else {
            float acc = b[o];
            for (int i = 0; i < IN_DIM; i++) acc += row[i] * x[i];
            y[o] = acc;
        }
    }
}

inline void rms_norm(const float* x, const float* w, float* y) {
    float sq = 0.0f;
    for (int i = 0; i < CHANNELS; i++) sq += x[i] * x[i];
    float inv = 1.0f / sqrtf(sq * (1.0f / CHANNELS) + RMS_EPS);
    for (int i = 0; i < CHANNELS; i++) y[i] = x[i] * inv * w[i];
}

struct BlockWeights {
    vector<float> attn_norm, qkv, out;
    vector<float> ffn_norm, gate_up, down;
};

struct Policy {
    vector<float> m_w, m_b, g_w, g_b;
    array<BlockWeights, BLOCKS> blocks;
    vector<float> final_norm;
    vector<float> m_head_w, n_head_w;
    float m_gain = 1.0f, n_gain = 1.0f;

    explicit Policy(const vector<unsigned char>& d) {
        Reader r(d);
        m_w = r.take(CHANNELS * MACHINE_FEATURE_DIM);
        m_b = r.take(CHANNELS);
        g_w = r.take(CHANNELS * GLOBAL_FEATURES);
        g_b = r.take(CHANNELS);
        for (int b = 0; b < BLOCKS; b++) {
            auto& blk = blocks[b];
            blk.attn_norm = r.take(CHANNELS);
            blk.qkv = r.take(3 * CHANNELS * CHANNELS);
            blk.out = r.take(CHANNELS * CHANNELS);
            blk.ffn_norm = r.take(CHANNELS);
            blk.gate_up = r.take(2 * FFN_DIM * CHANNELS);
            blk.down = r.take(CHANNELS * FFN_DIM);
        }
        final_norm = r.take(CHANNELS);
        m_head_w = r.take(LEVELS * CHANNELS);
        m_gain = r.take(1)[0];
        n_head_w = r.take(CHANNELS);
        n_gain = r.take(1)[0];
    }

    array<float, ACTION_COUNT> forward(const array<float, OBS_SIZE>& x) const {
        alignas(32) float tok[TOKENS][CHANNELS];
        alignas(32) float norm[TOKENS][CHANNELS];
        alignas(32) float q[TOKENS][CHANNELS];
        alignas(32) float k[TOKENS][CHANNELS];
        alignas(32) float v[TOKENS][CHANNELS];
        alignas(32) float att[TOKENS][CHANNELS];
        alignas(32) float proj[CHANNELS];
        alignas(32) float gbuf[FFN_DIM];
        alignas(32) float ubuf[FFN_DIM];

        for (int j = 0; j < MACHINES; j++) {
            float mfeat[MACHINE_FEATURE_DIM];
            for (int l = 0; l < LEVELS; l++) {
                int off = (l * MACHINES + j) * FEATURE_COUNT;
                for (int f = 0; f < FEATURE_COUNT; f++) {
                    mfeat[l * FEATURE_COUNT + f] = x[off + f];
                }
            }
            linear_bias<MACHINE_FEATURE_DIM, CHANNELS>(mfeat, m_w.data(), m_b.data(), tok[j]);
        }
        linear_bias<GLOBAL_FEATURES, CHANNELS>(
            x.data() + MACHINES * MACHINE_FEATURE_DIM, g_w.data(), g_b.data(), tok[MACHINES]);

        constexpr float scale = 1.0f / (2.0f * BLOCKS);
        constexpr float keep = 1.0f - scale;
        constexpr float attn_scale = 1.0f / static_cast<float>(HEAD_DIM);

        for (int b = 0; b < BLOCKS; b++) {
            const auto& blk = blocks[b];
            for (int t = 0; t < TOKENS; t++) {
                rms_norm(tok[t], blk.attn_norm.data(), norm[t]);
                linear_no_bias<CHANNELS, CHANNELS>(norm[t], blk.qkv.data(), q[t]);
                linear_no_bias<CHANNELS, CHANNELS>(
                    norm[t], blk.qkv.data() + CHANNELS * CHANNELS, k[t]);
                linear_no_bias<CHANNELS, CHANNELS>(
                    norm[t], blk.qkv.data() + 2 * CHANNELS * CHANNELS, v[t]);
            }
            for (int t = 0; t < TOKENS; t++) {
                for (int h = 0; h < HEADS; h++) {
                    int base = h * HEAD_DIM;
                    float scores[TOKENS];
                    float mx = -numeric_limits<float>::infinity();
                    for (int s = 0; s < TOKENS; s++) {
                        float dot = 0.0f;
                        for (int d = 0; d < HEAD_DIM; d++) dot += q[t][base + d] * k[s][base + d];
                        scores[s] = dot * attn_scale;
                        if (scores[s] > mx) mx = scores[s];
                    }
                    float sum = 0.0f;
                    for (int s = 0; s < TOKENS; s++) {
                        scores[s] = expf(scores[s] - mx);
                        sum += scores[s];
                    }
                    float inv_sum = 1.0f / sum;
                    for (int d = 0; d < HEAD_DIM; d++) att[t][base + d] = 0.0f;
                    for (int s = 0; s < TOKENS; s++) {
                        float p = scores[s] * inv_sum;
                        for (int d = 0; d < HEAD_DIM; d++) att[t][base + d] += p * v[s][base + d];
                    }
                }
            }
            for (int t = 0; t < TOKENS; t++) {
                linear_no_bias<CHANNELS, CHANNELS>(att[t], blk.out.data(), proj);
                for (int c = 0; c < CHANNELS; c++) tok[t][c] = keep * tok[t][c] + scale * proj[c];
            }
            for (int t = 0; t < TOKENS; t++) {
                rms_norm(tok[t], blk.ffn_norm.data(), norm[t]);
                linear_no_bias<CHANNELS, FFN_DIM>(norm[t], blk.gate_up.data(), gbuf);
                linear_no_bias<CHANNELS, FFN_DIM>(
                    norm[t], blk.gate_up.data() + FFN_DIM * CHANNELS, ubuf);
                for (int i = 0; i < FFN_DIM; i++) gbuf[i] = silu(gbuf[i]) * ubuf[i];
                linear_no_bias<FFN_DIM, CHANNELS>(gbuf, blk.down.data(), proj);
                for (int c = 0; c < CHANNELS; c++) tok[t][c] = keep * tok[t][c] + scale * proj[c];
            }
        }

        for (int t = 0; t < TOKENS; t++) {
            rms_norm(tok[t], final_norm.data(), norm[t]);
        }

        array<float, ACTION_COUNT> logits{};
        for (int j = 0; j < MACHINES; j++) {
            float ml[LEVELS];
            linear_no_bias<CHANNELS, LEVELS>(norm[j], m_head_w.data(), ml);
            for (int l = 0; l < LEVELS; l++) {
                logits[l * MACHINES + j] = ml[l] * m_gain;
            }
        }
        float nl = 0.0f;
        for (int c = 0; c < CHANNELS; c++) nl += n_head_w[c] * norm[MACHINES][c];
        logits[NOOP] = nl * n_gain;
        return logits;
    }
};

constexpr u128 U128_MAX = ~u128(0);
inline u128 sat_add(u128 a, u128 b) { return a > U128_MAX - b ? U128_MAX : a + b; }
inline u128 sat_mul(u128 a, u128 b) { return (a != 0 && b > U128_MAX / a) ? U128_MAX : a * b; }

struct Input {
    int N = MACHINES, L = LEVELS, T = 500;
    long long K = 1;
    array<long long, MACHINES> A{};
    array<array<long long, MACHINES>, LEVELS> C{};
};

struct State {
    u128 apples = 1;
    array<array<u128, MACHINES>, LEVELS> counts{};
    array<array<u128, MACHINES>, LEVELS> powers{};
    int turn = 0;
    vector<int> actions;

    explicit State(const Input& in) : apples(static_cast<u128>(in.K)) {
        for (int l = 0; l < LEVELS; l++) {
            counts[l].fill(1);
            powers[l].fill(0);
        }
        actions.reserve(in.T);
    }

    array<uint8_t, ACTION_COUNT> mask(const Input& in) const {
        array<uint8_t, ACTION_COUNT> m{};
        m[NOOP] = 1;
        for (int l = 0; l < LEVELS; l++) {
            for (int j = 0; j < MACHINES; j++) {
                u128 cost = static_cast<u128>(in.C[l][j]) * (powers[l][j] + 1);
                m[l * MACHINES + j] = (cost <= apples) ? 1 : 0;
            }
        }
        return m;
    }

    array<float, OBS_SIZE> features(const Input& in) const {
        array<float, OBS_SIZE> v{};
        u128 prod = 0;
        for (int j = 0; j < MACHINES; j++) {
            prod = sat_add(prod, sat_mul(sat_mul(static_cast<u128>(in.A[j]), counts[0][j]), powers[0][j]));
        }
        double prod_f = static_cast<double>(prod > 1 ? prod : 1);
        double ap = static_cast<double>(apples > 1 ? apples : 1);
        double log10_apples = log10(ap);
        double remaining = static_cast<double>(max(0, in.T - turn));
        double comb_vals[4] = {
            remaining >= 1.0 ? remaining : 0.0,
            remaining >= 2.0 ? remaining * (remaining - 1.0) / 2.0 : 0.0,
            remaining >= 3.0 ? remaining * (remaining - 1.0) * (remaining - 2.0) / 6.0 : 0.0,
            remaining >= 4.0 ? remaining * (remaining - 1.0) * (remaining - 2.0) * (remaining - 3.0) / 24.0 : 0.0,
        };
        double comb_log10[4];
        for (int l = 0; l < 4; l++) comb_log10[l] = comb_vals[l] > 0.0 ? log10(comb_vals[l]) : -10.0;
        double s_proj = ap;
        for (int j = 0; j < MACHINES; j++) {
            double a_f = static_cast<double>(in.A[j]);
            double p0 = static_cast<double>(powers[0][j]);
            double p1 = static_cast<double>(powers[1][j]);
            double p2 = static_cast<double>(powers[2][j]);
            double p3 = static_cast<double>(powers[3][j]);
            double b0 = static_cast<double>(counts[0][j]);
            double b1 = static_cast<double>(counts[1][j]);
            double b2 = static_cast<double>(counts[2][j]);
            double b3 = static_cast<double>(counts[3][j]);
            s_proj += a_f * p0 * b0 * comb_vals[0];
            s_proj += a_f * p0 * p1 * b1 * comb_vals[1];
            s_proj += a_f * p0 * p1 * p2 * b2 * comb_vals[2];
            s_proj += a_f * p0 * p1 * p2 * p3 * b3 * comb_vals[3];
        }
        double s_proj_safe = s_proj > 1.0 ? s_proj : 1.0;
        double log10_s_proj = log10(s_proj_safe);

        double log10_gains[LEVELS][MACHINES];
        double max_log10_gain = -10.0;
        for (int j = 0; j < MACHINES; j++) {
            double log10_a = log10(static_cast<double>(max(1LL, in.A[j])));
            double prefix_power_log10 = 0.0;
            for (int l = 0; l < LEVELS; l++) {
                double log10_count = log10(static_cast<double>(counts[l][j] > 1 ? counts[l][j] : 1));
                double log10_gain = (remaining > static_cast<double>(l))
                    ? (log10_a + prefix_power_log10 + log10_count + comb_log10[l])
                    : -10.0;
                log10_gains[l][j] = log10_gain;
                if (log10_gain > max_log10_gain) max_log10_gain = log10_gain;
                prefix_power_log10 += log10(static_cast<double>(powers[l][j] > 1 ? powers[l][j] : 1));
            }
        }
        double max_a = 1.0;
        for (int j = 0; j < MACHINES; j++) max_a = max(max_a, static_cast<double>(max(1LL, in.A[j])));
        for (int j = 0; j < MACHINES; j++) {
            double log10_a = log10(static_cast<double>(max(1LL, in.A[j])));
            double a_ratio = clamp(static_cast<double>(max(1LL, in.A[j])) / max_a, 0.0, 1.0);
            for (int l = 0; l < LEVELS; l++) {
                int off = (l * MACHINES + j) * FEATURE_COUNT;
                u128 next_cost = sat_mul(static_cast<u128>(in.C[l][j]), powers[l][j] + 1);
                double log10_cost = log10(static_cast<double>(next_cost > 1 ? next_cost : 1));
                double log10_count = log10(static_cast<double>(counts[l][j] > 1 ? counts[l][j] : 1));
                bool affordable = next_cost <= apples;
                double cost_frac = affordable ? clamp(static_cast<double>(next_cost) / ap, 0.0, 1.0) : 1.0;
                double power_rel = (l == 0) ? a_ratio : clamp(static_cast<double>(powers[l][j]) / (static_cast<double>(powers[l - 1][j]) + 1.0), 0.0, 1.0);
                double wait_turns = 0.0;
                if (!affordable) {
                    double deficit = static_cast<double>(next_cost - apples);
                    wait_turns = clamp(log2(1.0 + deficit / prod_f) / 10.0, 0.0, 1.0);
                }
                double log10_gain = log10_gains[l][j];
                double growth_rate = 0.0;
                if (l == 0) {
                    double rate = static_cast<double>(in.A[j]) * static_cast<double>(counts[0][j]) * static_cast<double>(powers[0][j]) / ap;
                    growth_rate = clamp(log2(1.0 + rate) / 8.0, 0.0, 1.0);
                } else {
                    double prev_cnt = static_cast<double>(counts[l - 1][j] > 1 ? counts[l - 1][j] : 1);
                    double rate = static_cast<double>(counts[l][j]) * static_cast<double>(powers[l][j]) / prev_cnt;
                    growth_rate = clamp(log2(1.0 + rate) / 8.0, 0.0, 1.0);
                }
                double log10_base_cost = log10(static_cast<double>(max(1LL, in.C[l][j])));
                v[off] = static_cast<float>(clamp(log10_cost / 20.0, 0.0, 1.0));
                v[off + 1] = static_cast<float>(clamp(log2(static_cast<double>(powers[l][j]) + 1.0) / 9.0, 0.0, 1.0));
                v[off + 2] = static_cast<float>(clamp(log10_count / 25.0, 0.0, 1.0));
                v[off + 3] = affordable ? 1.0f : 0.0f;
                v[off + 4] = static_cast<float>(clamp(((log10_cost - log10_apples) / 10.0) + 0.5, 0.0, 1.0));
                v[off + 5] = static_cast<float>(wait_turns);
                v[off + 6] = static_cast<float>(clamp((log10_gain - log10_cost + 2.0) / 14.0, 0.0, 1.0));
                v[off + 7] = static_cast<float>(clamp((log10_gain - log10_apples + 4.0) / 16.0, 0.0, 1.0));
                if (l == 0) {
                    v[off + 8] = static_cast<float>(clamp(log10_a / 2.0, 0.0, 1.0));
                } else {
                    v[off + 8] = powers[l][j] > 0 ? 1.0f : 0.0f;
                }
                v[off + 9] = static_cast<float>(clamp((log10_gain - max_log10_gain) / 4.0 + 1.0, 0.0, 1.0));
                v[off + 10] = static_cast<float>(growth_rate);
                v[off + 11] = static_cast<float>(clamp(log10_base_cost / 13.0, 0.0, 1.0));
                v[off + 12] = static_cast<float>(cost_frac);
                v[off + 13] = static_cast<float>(power_rel);
                v[off + 14] = static_cast<float>(clamp((log10_gain - log10_s_proj + 4.0) / 6.0, 0.0, 1.0));
                v[off + 15] = static_cast<float>(clamp((log10_cost - log10_s_proj + 6.0) / 8.0, 0.0, 1.0));
            }
        }
        int base = LEVELS * MACHINES * FEATURE_COUNT;
        v[base] = clamp(static_cast<float>(log2(ap)) / 128.0f, 0.0f, 1.0f);
        v[base + 1] = clamp(static_cast<float>(turn) / static_cast<float>(max(1, in.T)), 0.0f, 1.0f);
        v[base + 2] = clamp(static_cast<float>(log2(static_cast<double>(prod) + 1.0)) / 128.0f, 0.0f, 1.0f);
        v[base + 3] = clamp(static_cast<float>(log10_apples) / 38.0f, 0.0f, 1.0f);
        v[base + 4] = static_cast<float>(clamp(log2(remaining + 1.0) / 9.0, 0.0, 1.0));
        v[base + 5] = static_cast<float>(clamp(log2(1.0 + ap / prod_f) / 10.0, 0.0, 1.0));
        v[base + 6] = static_cast<float>(clamp(log2(s_proj_safe) / 128.0, 0.0, 1.0));
        return v;
    }

    void step(const Input& in, int action) {
        if (action != NOOP) {
            int l = action / MACHINES;
            int j = action % MACHINES;
            u128 cost = static_cast<u128>(in.C[l][j]) * (powers[l][j] + 1);
            apples -= cost;
            powers[l][j] += 1;
        }
        for (int l = 0; l < LEVELS; l++) {
            for (int j = 0; j < MACHINES; j++) {
                if (l == 0) {
                    u128 produced = static_cast<u128>(in.A[j]) * counts[0][j] * powers[0][j];
                    apples = sat_add(apples, produced);
                } else {
                    u128 produced = sat_mul(counts[l][j], powers[l][j]);
                    counts[l - 1][j] = sat_add(counts[l - 1][j], produced);
                }
            }
        }
        actions.push_back(action);
        turn += 1;
    }
};

State rollout(const Input& in, const Policy& p, bool greedy, mt19937& rng) {
    State s(in);
    for (int t = 0; t < in.T; t++) {
        auto m = s.mask(in);
        auto logits = p.forward(s.features(in));
        int chosen = NOOP;
        if (greedy) {
            float best = -numeric_limits<float>::infinity();
            for (int a = 0; a < ACTION_COUNT; a++) {
                if (m[a] && logits[a] > best) {
                    best = logits[a];
                    chosen = a;
                }
            }
        } else {
            float mx = -numeric_limits<float>::infinity();
            for (int a = 0; a < ACTION_COUNT; a++) if (m[a]) mx = max(mx, logits[a]);
            array<double, ACTION_COUNT> w{};
            double sum = 0.0;
            for (int a = 0; a < ACTION_COUNT; a++) {
                if (m[a]) {
                    w[a] = exp(static_cast<double>(logits[a] - mx) / TEMP);
                    sum += w[a];
                }
            }
            if (sum > 0.0) {
                discrete_distribution<int> dist(w.begin(), w.end());
                chosen = dist(rng);
            }
        }
        s.step(in, chosen);
    }
    return s;
}
}  // namespace

int main() {
    auto started = chrono::steady_clock::now();
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    Input in;
    if (!(cin >> in.N >> in.L >> in.T >> in.K)) return 0;
    for (int j = 0; j < in.N; j++) cin >> in.A[j];
    for (int l = 0; l < in.L; l++)
        for (int j = 0; j < in.N; j++) cin >> in.C[l][j];

    Policy p(decode(packed_data));
    mt19937 rng(42);
    auto r0 = chrono::steady_clock::now();
    State best = rollout(in, p, true, rng);
    long long max_rollout_ms =
        chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - r0).count();
    for (int i = 1; i < SAMPLES; i++) {
        if (TIME_LIMIT_MS > 0) {
            auto elapsed = chrono::duration_cast<chrono::milliseconds>(
                               chrono::steady_clock::now() - started)
                               .count();
            if (elapsed + max_rollout_ms + 50 >= TIME_LIMIT_MS) break;
        }
        auto rt = chrono::steady_clock::now();
        State cand = rollout(in, p, false, rng);
        long long dur =
            chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - rt).count();
        if (dur > max_rollout_ms) max_rollout_ms = dur;
        if (cand.apples > best.apples) best = move(cand);
    }
    for (int a : best.actions) {
        if (a == NOOP) cout << -1 << '\n';
        else cout << (a / MACHINES) << ' ' << (a % MACHINES) << '\n';
    }
    return 0;
}
"""


def render_source(
    payload: bytes,
    *,
    channels: int,
    blocks: int,
    heads: int,
    tensor_count: int,
    samples: int,
    temperature: float,
    time_limit_ms: int,
) -> str:
    return (
        CPP.replace("@DATA@", chunks(base91(payload)))
        .replace("@CHANNELS@", str(channels))
        .replace("@BLOCKS@", str(blocks))
        .replace("@HEADS@", str(heads))
        .replace("@TENSOR_COUNT@", str(tensor_count))
        .replace("@SAMPLES@", str(samples))
        .replace("@TEMP@", repr(temperature))
        .replace("@TIME_LIMIT_MS@", str(time_limit_ms))
    )


def select_best_quant(
    state: dict[str, Any],
    *,
    channels: int,
    blocks: int,
    heads: int,
    samples: int,
    temperature: float,
    time_limit_ms: int,
    max_bytes: int,
) -> tuple[str, bytes, str]:
    tensors = expected_tensors(channels, blocks)
    for candidate in ("fp32", "fp16", "q8", "q4"):
        payload = pack_state(state, channels, blocks, quant=candidate)
        source = render_source(
            payload,
            channels=channels,
            blocks=blocks,
            heads=heads,
            tensor_count=len(tensors),
            samples=samples,
            temperature=temperature,
            time_limit_ms=time_limit_ms,
        )
        if len(source.encode("utf-8")) <= max_bytes:
            return candidate, payload, source
    raise ValueError(f"even q4 exceeds max_bytes={max_bytes}")


def latest_run() -> Path:
    runs = [
        path
        for path in (ROOT / "contests/ahc-058/artifacts/ppo").glob("run_*")
        if (path / "checkpoint_latest.pt").exists()
    ]
    if not runs:
        raise FileNotFoundError("no completed AHC058 PPO run")
    return max(runs, key=lambda path: path.stat().st_mtime)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--time-limit-ms", type=int, default=1700)
    parser.add_argument("--quant", choices=("auto", "fp32", "fp16", "q8", "q4"), default="auto")
    parser.add_argument("--max-bytes", type=int, default=MAX_SUBMIT_BYTES)
    args = parser.parse_args()
    if args.samples <= 0 or args.temperature <= 0 or args.time_limit_ms < 0:
        parser.error("samples/temperature must be positive and time-limit-ms must be non-negative")
    if args.checkpoint is not None:
        checkpoint = args.checkpoint
        ckpt_data: dict[str, Any] = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config: dict[str, Any] = ckpt_data.get("config", {})
        run_dir = args.run_dir or checkpoint.parent.parent
    else:
        run_dir = args.run_dir or latest_run()
        config = json.loads((run_dir / "config.json").read_text())
        checkpoint = run_dir / "checkpoint_latest.pt"
        ckpt_data = torch.load(checkpoint, map_location="cpu", weights_only=False)

    channels = int(config["model_channels"])
    blocks = int(config["model_blocks"])
    heads = int(config.get("model_heads", 4))
    PPOModel(channels, blocks, heads)
    state: dict[str, Any] = ckpt_data["model"]

    if args.quant == "auto":
        chosen_quant, payload, source = select_best_quant(
            state,
            channels=channels,
            blocks=blocks,
            heads=heads,
            samples=args.samples,
            temperature=args.temperature,
            time_limit_ms=args.time_limit_ms,
            max_bytes=args.max_bytes,
        )
    else:
        chosen_quant = args.quant
        tensors = expected_tensors(channels, blocks)
        payload = pack_state(state, channels, blocks, quant=chosen_quant)
        source = render_source(
            payload,
            channels=channels,
            blocks=blocks,
            heads=heads,
            tensor_count=len(tensors),
            samples=args.samples,
            temperature=args.temperature,
            time_limit_ms=args.time_limit_ms,
        )

    output = args.output or run_dir / f"submit_transformer_{chosen_quant}.cpp"
    output.write_text(source)
    source_bytes = len(source.encode("utf-8"))
    print(f"checkpoint={checkpoint}")
    print(f"quant={chosen_quant}")
    print(f"packed_bytes={len(payload)}")
    print(f"source_bytes={source_bytes} ({source_bytes / 1024:.1f} KiB)")
    print(f"output={output}")


if __name__ == "__main__":
    main()
