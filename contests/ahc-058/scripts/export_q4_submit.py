"""AHC058 policy を q4 量子化スタンドアロン C++20 提出コードへ変換する。"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import torch

from ahcrl.contests.ahc058.encoder import ACTION_COUNT, NUM_FEATURES
from ahcrl.contests.ahc058.model import PPOModel

ROOT = Path(__file__).resolve().parents[3]
ALPHABET = (
    'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$%&()*+,./:;<=>?@[]^_`{|}~"'
)


def expected_tensors(channels: int, blocks: int) -> tuple[tuple[str, tuple[int, ...]], ...]:
    tensors: list[tuple[str, tuple[int, ...]]] = [
        ("policy.layers.0.weight", (channels, NUM_FEATURES)),
        ("policy.layers.0.bias", (channels,)),
    ]
    for block in range(blocks):
        layer_idx = 2 + block * 2
        tensors.append((f"policy.layers.{layer_idx}.weight", (channels, channels)))
        tensors.append((f"policy.layers.{layer_idx}.bias", (channels,)))
    readout_idx = 2 + blocks * 2
    tensors.append((f"policy.layers.{readout_idx}.weight", (ACTION_COUNT, channels)))
    tensors.append((f"policy.layers.{readout_idx}.output_gain", ()))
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


def pack(checkpoint: Path, channels: int, blocks: int, *, quant: str = "q4") -> bytes:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    tensors = expected_tensors(channels, blocks)
    packed = bytearray(b"A058Q4\x01") + struct.pack("<H", len(tensors))
    for name, shape in tensors:
        tensor = state.get(name)
        expected_count = 1
        for dimension in shape:
            expected_count *= dimension
        if not isinstance(tensor, torch.Tensor) or tensor.numel() != expected_count:
            raise ValueError(f"checkpoint tensor mismatch: {name}")
        values = tensor.float().contiguous().reshape(-1)
        count = values.numel()
        if quant == "fp32":
            packed += b"\x02" + struct.pack("<I", count)
            packed += values.to(torch.float32).numpy().tobytes()
            continue
        if quant == "fp16" or count < 2048:
            packed += b"\x01" + struct.pack("<I", count)
            packed += values.to(torch.float16).numpy().tobytes()
            continue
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
    return bytes(packed)


CPP = r"""#include <algorithm>
#include <array>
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
constexpr int FEATURE_COUNT = 4;
constexpr int OBS_SIZE = LEVELS * MACHINES * FEATURE_COUNT + 4;
constexpr int CHANNELS = @CHANNELS@;
constexpr int BLOCKS = @BLOCKS@;
constexpr int TENSOR_COUNT = @TENSOR_COUNT@;
constexpr int SAMPLES = @SAMPLES@;
constexpr double TEMP = @TEMP@;

const string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$%&()*+,./:;<=>?@[]^_`{|}~\"";
const string packed_data =
@DATA@
;

vector<unsigned char> decode(const string& s) {
    array<int, 256> d;
    d.fill(-1);
    for (int i = 0; i < 91; i++) d[(unsigned char)alphabet[i]] = i;
    vector<unsigned char> o;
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
        const char m[] = "A058Q4";
        for (int i = 0; i < 6; i++)
            if (d.at(p++) != (unsigned char)m[i]) throw runtime_error("bad q4 magic");
        if (d.at(p++) != 1) throw runtime_error("bad q4 version");
        if (u16() != TENSOR_COUNT) throw runtime_error("bad q4 tensor count");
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
        if (n != want) throw runtime_error("q4 shape");
        vector<float> v(n);
        if (mode == 2) {
            for (uint32_t i = 0; i < n; i++) v[i] = f32();
        } else if (mode == 1) {
            for (uint32_t i = 0; i < n; i++) v[i] = half();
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
            throw runtime_error("q4 mode");
        }
        return v;
    }
};

inline float gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

struct Policy {
    vector<float> w0, b0;
    vector<vector<float>> wb, bb;
    vector<float> wr;
    float gain = 1.0f;

    explicit Policy(const vector<unsigned char>& d) {
        Reader r(d);
        w0 = r.take(CHANNELS * OBS_SIZE);
        b0 = r.take(CHANNELS);
        wb.resize(BLOCKS);
        bb.resize(BLOCKS);
        for (int k = 0; k < BLOCKS; k++) {
            wb[k] = r.take(CHANNELS * CHANNELS);
            bb[k] = r.take(CHANNELS);
        }
        wr = r.take(ACTION_COUNT * CHANNELS);
        gain = r.take(1)[0];
    }

    array<float, ACTION_COUNT> forward(const array<float, OBS_SIZE>& x) const {
        array<float, CHANNELS> h{}, nxt{};
        for (int o = 0; o < CHANNELS; o++) {
            float acc = b0[o];
            const float* row = &w0[o * OBS_SIZE];
            for (int i = 0; i < OBS_SIZE; i++) acc += row[i] * x[i];
            h[o] = gelu(acc);
        }
        for (int k = 0; k < BLOCKS; k++) {
            const auto& w = wb[k];
            const auto& b = bb[k];
            for (int o = 0; o < CHANNELS; o++) {
                float acc = b[o];
                const float* row = &w[o * CHANNELS];
                for (int i = 0; i < CHANNELS; i++) acc += row[i] * h[i];
                nxt[o] = gelu(acc);
            }
            h = nxt;
        }
        array<float, ACTION_COUNT> logits{};
        for (int o = 0; o < ACTION_COUNT; o++) {
            float acc = 0.0f;
            const float* row = &wr[o * CHANNELS];
            for (int i = 0; i < CHANNELS; i++) acc += row[i] * h[i];
            logits[o] = acc * gain;
        }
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
        for (int l = 0; l < LEVELS; l++) {
            for (int j = 0; j < MACHINES; j++) {
                int off = (l * MACHINES + j) * FEATURE_COUNT;
                u128 next_cost = sat_mul(static_cast<u128>(in.C[l][j]), powers[l][j] + 1);
                double nc = static_cast<double>(next_cost > 1 ? next_cost : 1);
                v[off] = static_cast<float>(clamp(log10(nc) / 15.0, 0.0, 1.0));
                v[off + 1] = static_cast<float>(clamp(log2(static_cast<double>(powers[l][j]) + 1.0) / 9.0, 0.0, 1.0));
                double cnt = static_cast<double>(counts[l][j] > 1 ? counts[l][j] : 1);
                v[off + 2] = static_cast<float>(clamp(log10(cnt) / 20.0, 0.0, 1.0));
                v[off + 3] = (l == 0) ? clamp(static_cast<float>(log10(static_cast<float>(in.A[j])) / 2.0f), 0.0f, 1.0f) : 0.0f;
            }
        }
        u128 prod = 0;
        for (int j = 0; j < MACHINES; j++) {
            prod = sat_add(prod, sat_mul(sat_mul(static_cast<u128>(in.A[j]), counts[0][j]), powers[0][j]));
        }
        int base = LEVELS * MACHINES * FEATURE_COUNT;
        double ap = static_cast<double>(apples > 1 ? apples : 1);
        v[base] = clamp(static_cast<float>(log2(ap)) / 128.0f, 0.0f, 1.0f);
        v[base + 1] = clamp(static_cast<float>(turn) / static_cast<float>(max(1, in.T)), 0.0f, 1.0f);
        v[base + 2] = clamp(static_cast<float>(log2(static_cast<double>(prod) + 1.0)) / 128.0f, 0.0f, 1.0f);
        v[base + 3] = clamp(static_cast<float>(log10(ap)) / 38.0f, 0.0f, 1.0f);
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
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    Input in;
    if (!(cin >> in.N >> in.L >> in.T >> in.K)) return 0;
    for (int j = 0; j < in.N; j++) cin >> in.A[j];
    for (int l = 0; l < in.L; l++)
        for (int j = 0; j < in.N; j++) cin >> in.C[l][j];

    Policy p(decode(packed_data));
    mt19937 rng(42);
    State best = rollout(in, p, true, rng);
    for (int i = 1; i < SAMPLES; i++) {
        State cand = rollout(in, p, false, rng);
        if (cand.apples > best.apples) best = move(cand);
    }
    for (int a : best.actions) {
        if (a == NOOP) cout << -1 << '\n';
        else cout << (a / MACHINES) << ' ' << (a % MACHINES) << '\n';
    }
    return 0;
}
"""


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
    parser.add_argument("--quant", choices=("q4", "fp16", "fp32"), default="fp16")
    args = parser.parse_args()
    if args.samples <= 0 or args.temperature <= 0:
        parser.error("samples and temperature must be positive")
    if args.checkpoint is not None:
        checkpoint = args.checkpoint
        ckpt_data: dict[str, Any] = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config: dict[str, Any] = ckpt_data.get("config", {})
        run_dir = args.run_dir or checkpoint.parent.parent
    else:
        run_dir = args.run_dir or latest_run()
        config = json.loads((run_dir / "config.json").read_text())
        checkpoint = run_dir / "checkpoint_latest.pt"
    channels = int(config["model_channels"])
    blocks = int(config["model_blocks"])
    output = args.output or run_dir / "submit_q4.cpp"
    # Instantiation makes architecture incompatibilities fail before packing.
    PPOModel(channels, blocks)
    tensors = expected_tensors(channels, blocks)
    payload = pack(checkpoint, channels, blocks, quant=args.quant)
    source = (
        CPP.replace("@DATA@", chunks(base91(payload)))
        .replace("@CHANNELS@", str(channels))
        .replace("@BLOCKS@", str(blocks))
        .replace("@TENSOR_COUNT@", str(len(tensors)))
        .replace("@SAMPLES@", str(args.samples))
        .replace("@TEMP@", repr(args.temperature))
    )
    output.write_text(source)
    print(f"checkpoint={checkpoint}")
    print(f"quant={args.quant}")
    print(f"packed_bytes={len(payload)}")
    print(f"source_bytes={len(source.encode('utf-8'))}")
    print(f"output={output}")


if __name__ == "__main__":
    main()
