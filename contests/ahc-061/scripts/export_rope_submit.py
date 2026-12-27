"""Export an AHC061 ch64blocks4 RoPE checkpoint as a single-file C++ submission."""

from __future__ import annotations

import argparse
import heapq
import math
import re
import struct
from collections import Counter
from pathlib import Path

import torch

from ahcrl.contests.ahc061.train_ppo import create_model
from ahcrl.export import base91_encode

SOURCE_LIMIT = 512 * 1024
SCRIPTS = Path(__file__).resolve().parent
HUFF_MAX_BITS = 15


def _compact_cpp(source: str) -> str:
    """Strip leading indentation and comment-only lines outside raw string literals."""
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


def _c_raw_string(s: str) -> str:
    for idx in range(100):
        delim = f"Q{idx}"
        if f'){delim}"' not in s:
            return f'R"{delim}({s}){delim}"'
    raise RuntimeError("could not find an unused raw-string delimiter")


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


def huffman_compress(data: bytes) -> bytes:
    """Losslessly compress bytes with 15-bit length-limited canonical Huffman coding."""
    if not data:
        return b"HF1\x00" + struct.pack("<I", 0) + bytes(256) + bytes(4)
    counts = Counter(data)
    lens = [0] * 256
    if len(counts) == 1:
        only_sym = next(iter(counts))
        lens[only_sym] = 1
    else:
        heap: list[tuple[int, int, object]] = []
        uid = 0
        for sym, cnt in counts.items():
            heapq.heappush(heap, (cnt, uid, sym))
            uid += 1
        while len(heap) > 1:
            c1, _, n1 = heapq.heappop(heap)
            c2, _, n2 = heapq.heappop(heap)
            heapq.heappush(heap, (c1 + c2, uid, (n1, n2)))
            uid += 1

        def assign(node: object, depth: int) -> None:
            if isinstance(node, int):
                lens[node] = depth
            else:
                left, right = node  # type: ignore[misc]
                assign(left, depth + 1)
                assign(right, depth + 1)

        assign(heap[0][2], 0)
        for s in range(256):
            if lens[s] > HUFF_MAX_BITS:
                lens[s] = HUFF_MAX_BITS
        limit = 1 << HUFF_MAX_BITS
        kraft = sum(1 << (HUFF_MAX_BITS - lv) for lv in lens if lv > 0)
        while kraft > limit:
            cand = min(
                (s for s in range(256) if 0 < lens[s] < HUFF_MAX_BITS),
                key=lambda s: (counts[s], -lens[s]),
            )
            kraft -= 1 << (HUFF_MAX_BITS - lens[cand] - 1)
            lens[cand] += 1

    codes = [0] * 256
    code = 0
    for length in range(1, HUFF_MAX_BITS + 1):
        for s in range(256):
            if lens[s] == length:
                codes[s] = code
                code += 1
        code <<= 1

    out = bytearray(b"HF1\x00" + struct.pack("<I", len(data)) + bytes(lens))
    bitbuf = 0
    nbits = 0
    for byte in data:
        lv = lens[byte]
        bitbuf = (bitbuf << lv) | codes[byte]
        nbits += lv
        while nbits >= 8:
            nbits -= 8
            out.append((bitbuf >> nbits) & 0xFF)
        bitbuf &= (1 << nbits) - 1
    if nbits > 0:
        out.append((bitbuf << (8 - nbits)) & 0xFF)
    out.extend(b"\x00\x00\x00\x00")
    return bytes(out)


def huffman_decompress(src: bytes) -> bytes:
    """Reference Python decoder mirroring C++ maybe_huff_decode()."""
    if len(src) < 264 or src[:4] != b"HF1\x00":
        return src
    out_len = struct.unpack_from("<I", src, 4)[0]
    lens = src[8:264]
    lut = [0] * (1 << HUFF_MAX_BITS)
    code = 0
    for length in range(1, HUFF_MAX_BITS + 1):
        for s in range(256):
            if lens[s] == length:
                base = code << (HUFF_MAX_BITS - length)
                fill = 1 << (HUFF_MAX_BITS - length)
                entry = (s << 4) | length
                lut[base : base + fill] = [entry] * fill
                code += 1
        code <<= 1
    out = bytearray()
    buf = 0
    nbits = 0
    pos = 264
    mask = (1 << HUFF_MAX_BITS) - 1
    while len(out) < out_len:
        while nbits < HUFF_MAX_BITS and pos < len(src):
            buf = (buf << 8) | src[pos]
            pos += 1
            nbits += 8
        entry = lut[(buf >> (nbits - HUFF_MAX_BITS)) & mask]
        out.append(entry >> 4)
        nbits -= entry & 15
        buf &= (1 << nbits) - 1
    return bytes(out)


def _minify_cpp(code: str) -> str:
    """Safely strip redundant C++ whitespace outside literals and preprocessor directives."""
    placeholders: list[str] = []

    def mask(m: re.Match[str]) -> str:
        idx = len(placeholders)
        placeholders.append(m.group(0))
        return f"\x00STR{idx}\x00"

    code = re.sub(r'R"([A-Za-z0-9_]*)\([\s\S]*?\)\1"', mask, code)
    code = re.sub(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', mask, code)
    code = re.sub(r"//[^\n]*", "", code)
    code = re.sub(r"/\*[\s\S]*?\*/", "", code)

    out_lines: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if not buf:
            return
        s = re.sub(r"[ \t]+", " ", " ".join(buf)).strip()
        s = re.sub(r"\bconstexpr (int|bool) ([A-Za-z_]\w*\s*=)", r"const \1 \2", s)
        s = re.sub(
            r"\bstatic_cast<(int|float|double|size_t|uint64_t|uint16_t|unsigned char)>\(",
            r"(\1)(",
            s,
        )
        s = re.sub(r"\(int\)\(", "int(", s)
        s = re.sub(r"\(float\)\(", "float(", s)
        s = re.sub(r"\(double\)\(", "double(", s)
        s = re.sub(r"\(size_t\)\(", "size_t(", s)
        s = re.sub(r"\(uint64_t\)\(", "uint64_t(", s)
        s = re.sub(r"\(uint16_t\)\(", "uint16_t(", s)
        s = re.sub(r" *([{}();,\[\]?:]) *", r"\1", s)
        s = re.sub(r" *([=<>!&|^~*%]) *", r"\1", s)
        s = re.sub(r"(?<!\+) *\+ *(?!\+)", "+", s)
        s = re.sub(r"(?<!-) *- *(?!-)", "-", s)
        s = re.sub(r" */ *(?![/*])", "/", s)
        s = re.sub(r"\bfloat\b", "qF", s)
        s = re.sub(r"\bdouble\b", "qD", s)
        s = re.sub(r"\buint64_t\b", "qU", s)
        s = re.sub(r"\bvector<", "qV<", s)
        for idx, old in enumerate(
            (
                "ParticleFilterSmc",
                "PurePolicyValueModel",
                "predict_opponent_moves",
                "build_critic_features",
                "official_score_f64",
                "get_candidates",
                "simulate_step",
                "forward_policy_tta",
                "forward_value_tta",
                "forward_value_orient",
                "endgame_beam_search",
                "compact_filters",
                "SEARCH_REWARD_STD_TABLE",
                "SEARCH_TWO_STEP_CHILD_K",
                "SEARCH_ENDGAME_TURNS",
                "SEARCH_ENDGAME_BEAM",
                "SEARCH_POLICY_WEIGHT",
                "SEARCH_TIME_LIMIT_MS",
                "SEARCH_CHILD_PF_PARTICLES",
                "SEARCH_MC_ENDGAME_TURNS",
                "SEARCH_MC_TWO_STEP_SAMPLES",
                "SEARCH_MC_TWO_STEP_WEIGHT",
                "SEARCH_MC_TWO_STEP_K",
                "ACTION_FEATURE_DIM",
                "MAX_PLAYERS",
                "PAD_TOKENS",
                "HEAD_DIM",
                "TensorMap",
                "child_filters",
                "root_candidates",
                "reward_scale",
                "elapsed_ms",
                "candidates",
                "pfilters",
            )
        ):
            s = re.sub(rf"\b{old}\b", f"q{idx}_", s)
        s = s.replace(
            "using namespace std;",
            "using namespace std;using qF=float;using qD=double;using qU=uint64_t;"
            "template<class T>using qV=vector<T>;",
            1,
        )
        out_lines.append(s)
        buf.clear()

    for line in code.splitlines():
        st = line.strip()
        if not st:
            continue
        if st.startswith("#"):
            flush()
            out_lines.append(st)
        else:
            buf.append(st)
    flush()
    res = "\n".join(out_lines) + "\n"
    for i, val in enumerate(placeholders):
        res = res.replace(f"\x00STR{i}\x00", val)
    return res


def render(
    weights: bytes,
    gamma: float,
    reward_std_table: list[float],
    time_limit_ms: int,
    *,
    pf_particles: int = 4096,
    child_pf_particles: int = 512,
    top_k: int = 6,
    policy_weight: float = 0.15,
    value_tta: int = 2,
    two_step_k: int = 3,
    two_step_child_k: int = 3,
    late_three_step_turn: int = 75,
    endgame_turns: int = 6,
    endgame_beam: int = 16,
    endgame_k: int = 5,
    endgame_pw: float = 0.15,
    m2_exact_last2: bool = True,
    mc_min_u: int = 3,
    mc_min_m: int = 6,
    mc_samples: int = 6,
    mc_endgame_turns: int = 3,
    mc_two_step_k: int = 2,
    mc_two_step_samples: int = 2,
    mc_two_step_weight: float = 0.5,
    u1m2_dedicated: bool = False,
    u1m2_horizon: int = 14,
    u1m2_end_full: int = 18,
    u1m2_target_ms: float = 1855.0,
    u1m2_prior_w: float = 12.0,
) -> str:
    if len(reward_std_table) != 35:
        raise ValueError(f"expected 35 per-MU reward_std entries, got {len(reward_std_table)}")
    if value_tta not in (1, 2):
        raise ValueError(f"value_tta must be 1 or 2, got {value_tta}")

    payload = huffman_compress(weights)
    if huffman_decompress(payload) != weights:
        raise RuntimeError("Huffman round-trip verification failed")

    encoded_literal = _c_raw_string(base91_encode(payload))
    std_table_literal = ", ".join(f"{v:.8g}" for v in reward_std_table)
    m2_last2 = "true" if m2_exact_last2 else "false"
    mc_constants = ""
    if mc_samples > 0:
        mc_constants = (
            "#define AHC061_MC_HYB 1\n"
            f"constexpr int SEARCH_MC_MIN_U = {mc_min_u};\n"
            f"constexpr int SEARCH_MC_MIN_M = {mc_min_m};\n"
            f"constexpr int SEARCH_MC_SAMPLES = {mc_samples};\n"
            f"constexpr int SEARCH_MC_ENDGAME_TURNS = {mc_endgame_turns};\n"
            f"constexpr int SEARCH_MC_TWO_STEP_K = {mc_two_step_k};\n"
            f"constexpr int SEARCH_MC_TWO_STEP_SAMPLES = {mc_two_step_samples};\n"
            f"constexpr double SEARCH_MC_TWO_STEP_WEIGHT = {mc_two_step_weight};\n"
        )
    u1m2_constants = ""
    if u1m2_dedicated:
        u1m2_constants = (
            "#define AHC061_U1M2_DEDICATED 1\n"
            f"constexpr int SEARCH_U1M2_HORIZON = {u1m2_horizon};\n"
            f"constexpr int SEARCH_U1M2_END_FULL = {u1m2_end_full};\n"
            f"constexpr double SEARCH_U1M2_TARGET_MS = {u1m2_target_ms};\n"
            f"constexpr double SEARCH_U1M2_PRIOR_W = {u1m2_prior_w};\n"
        )

    model_inc = _compact_cpp((SCRIPTS / "rope_submit_model.inc").read_text())
    game_inc = _compact_cpp((SCRIPTS / "rope_submit_game.inc").read_text())
    u1m2_inc = _compact_cpp((SCRIPTS / "u1m2_search.inc").read_text()) if u1m2_dedicated else ""
    search_inc = _compact_cpp((SCRIPTS / "rope_submit_search.inc").read_text())
    if mc_samples == 0:
        mc0 = search_inc.index("#ifdef AHC061_MC_HYB\nPII mc_hyb_search(")
        mc1 = search_inc.index("PII choose_action(")
        search_inc = search_inc[:mc0] + search_inc[mc1:]

    avx2_guard = (
        "#if defined(__x86_64__) && !defined(__APPLE__) && defined(__GNUC__) && !defined(__clang__)"
    )
    preamble = _compact_cpp(f"""{avx2_guard}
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
#include <unordered_map>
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

constexpr int MODEL_CHANNELS = 64;
constexpr int MODEL_BLOCKS = 4;
constexpr double SEARCH_GAMMA = {gamma:.8f};
constexpr double SEARCH_REWARD_STD_TABLE[35] = {{{std_table_literal}}};
constexpr int SEARCH_TOP_K = {top_k};
constexpr double SEARCH_POLICY_WEIGHT = {policy_weight:.8f};
constexpr int SEARCH_TIME_LIMIT_MS = {time_limit_ms};
constexpr int SEARCH_VALUE_TTA = {value_tta};
constexpr int SEARCH_TWO_STEP_K = {two_step_k};
constexpr int SEARCH_TWO_STEP_CHILD_K = {two_step_child_k};
constexpr int SEARCH_LATE_THREE_STEP_TURN = {late_three_step_turn};
constexpr int SEARCH_ENDGAME_TURNS = {endgame_turns};
constexpr int SEARCH_ENDGAME_BEAM = {endgame_beam};
constexpr int SEARCH_ENDGAME_K = {endgame_k};
constexpr double SEARCH_ENDGAME_PW = {endgame_pw};
constexpr bool SEARCH_M2_EXACT_LAST2 = {m2_last2};
constexpr int SEARCH_CHILD_PF_PARTICLES = {child_pf_particles};
{mc_constants}{u1m2_constants}
auto g_start_time = chrono::steady_clock::now();

inline double elapsed_ms() {{
    return chrono::duration<double, milli>(chrono::steady_clock::now() - g_start_time).count();
}}

const string kBase91Alphabet =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    "!#$%&()*+,./:;<=>?@[]^_`{{|}}~\\"";

const string kEncodedModel =
{encoded_literal};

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
    if (v >= 0) {{
        out.push_back(static_cast<unsigned char>((b | (static_cast<uint32_t>(v) << n)) & 255));
    }}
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
""")

    epilogue = _compact_cpp("""}  // namespace

int main() {
#if AHC_USE_AVX2
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
    g_start_time = chrono::steady_clock::now();
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    State st;
    int input_n = 0;
    cin >> input_n >> st.m >> st.turn >> st.u;
    st.turn = 0;
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) cin >> st.values[i][j];
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            st.owner[i][j] = -1;
            st.level[i][j] = 0;
        }
    }
    for (int p = 0; p < st.m; ++p) {
        int sx = 0, sy = 0;
        cin >> sx >> sy;
        st.pos[p] = {sx, sy};
        st.owner[sx][sy] = p;
        st.level[sx][sy] = 1;
    }

    vector<ParticleFilterSmc> pfilters;
    for (int p = 1; p < st.m; ++p) {
        pfilters.emplace_back(
            PF_PARTICLES, 0xa0761d6478bd642fULL ^ (static_cast<uint64_t>(p) << 32)
        );
    }
    PurePolicyValueModel model(decode_base91(kEncodedModel));

    for (int turn = 0; turn < T; ++turn) {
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
    }
#ifdef AHC061_BENCH_STATS
    cerr << "SEARCH_STATS"
         << " policy=" << g_stats.policy
         << " one_ply=" << g_stats.one_ply
         << " value=" << g_stats.value
         << " time_skip=" << g_stats.time_skip
         << " elapsed_ms=" << elapsed_ms()
         << '\\n';
#endif
    return 0;
}
""")

    cpp = preamble + model_inc + game_inc + u1m2_inc + search_inc + epilogue
    raw_bytes = cpp.encode("ascii")
    if len(raw_bytes) + raw_bytes.count(b"\n") > SOURCE_LIMIT:
        cpp = _minify_cpp(cpp)
    return cpp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-limit-ms", type=int, default=1835)
    parser.add_argument("--pf-particles", type=int, default=4096)
    parser.add_argument("--child-pf-particles", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--policy-weight", type=float, default=0.15)
    parser.add_argument("--value-tta", type=int, default=2, choices=[1, 2])
    parser.add_argument("--two-step-k", type=int, default=3)
    parser.add_argument("--two-step-child-k", type=int, default=3)
    parser.add_argument("--late-three-step-turn", type=int, default=75)
    parser.add_argument("--endgame-turns", type=int, default=6)
    parser.add_argument("--endgame-beam", type=int, default=16)
    parser.add_argument("--endgame-k", type=int, default=5)
    parser.add_argument("--endgame-pw", type=float, default=0.15)
    parser.add_argument("--m2-exact-last2", action="store_true", default=True)
    parser.add_argument("--no-m2-exact-last2", dest="m2_exact_last2", action="store_false")
    parser.add_argument("--mc-min-u", type=int, default=3)
    parser.add_argument("--mc-min-m", type=int, default=6)
    parser.add_argument("--mc-samples", type=int, default=6)
    parser.add_argument("--mc-endgame-turns", type=int, default=3)
    parser.add_argument("--mc-two-step-k", type=int, default=2)
    parser.add_argument("--mc-two-step-samples", type=int, default=2)
    parser.add_argument("--mc-two-step-weight", type=float, default=0.5)
    parser.add_argument("--u1m2-valnet", type=Path, default=None)
    parser.add_argument("--u1m2-polnet", type=Path, default=None)
    parser.add_argument("--u1m2-horizon", type=int, default=14)
    parser.add_argument("--u1m2-end-full", type=int, default=18)
    parser.add_argument("--u1m2-target-ms", type=float, default=1855.0)
    parser.add_argument("--u1m2-prior-w", type=float, default=12.0)
    args = parser.parse_args()
    if args.two_step_k >= 2 and args.top_k < 2:
        parser.error("--two-step-k >= 2 requires --top-k >= 2")
    if args.child_pf_particles < 0:
        parser.error("--child-pf-particles must be >= 0")
    if args.mc_samples < 0:
        parser.error("--mc-samples must be >= 0")
    if args.mc_two_step_samples < 1:
        parser.error("--mc-two-step-samples must be >= 1")
    if (args.u1m2_valnet is None) != (args.u1m2_polnet is None):
        parser.error("--u1m2-valnet and --u1m2-polnet must be provided together")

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
    if not stats.get("per_mu"):
        parser.error("expected per-MU reward_scaler statistics in checkpoint")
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

    mean, invstd = normalizer.effective_affine()
    tensor_items: list[tuple[str, torch.Tensor]] = [
        *model.named_parameters(),
        ("obs_mean", mean.flatten()),
        ("obs_invstd", invstd.flatten()),
    ]
    u1m2_dedicated = args.u1m2_valnet is not None and args.u1m2_polnet is not None
    if args.u1m2_valnet is not None and args.u1m2_polnet is not None:
        val_sd = torch.load(args.u1m2_valnet, map_location="cpu", weights_only=False)
        pol_sd = torch.load(args.u1m2_polnet, map_location="cpu", weights_only=False)
        tensor_items.extend(val_sd.items())
        tensor_items.extend(pol_sd.items())
    weights = b"".join(pack_tensor(name, tensor) for name, tensor in tensor_items)

    source = render(
        weights,
        config.gamma,
        reward_std_table,
        args.time_limit_ms,
        pf_particles=args.pf_particles,
        child_pf_particles=args.child_pf_particles,
        top_k=args.top_k,
        policy_weight=args.policy_weight,
        value_tta=args.value_tta,
        two_step_k=args.two_step_k,
        two_step_child_k=args.two_step_child_k,
        late_three_step_turn=args.late_three_step_turn,
        endgame_turns=args.endgame_turns,
        endgame_beam=args.endgame_beam,
        endgame_k=args.endgame_k,
        endgame_pw=args.endgame_pw,
        m2_exact_last2=args.m2_exact_last2,
        mc_min_u=args.mc_min_u,
        mc_min_m=args.mc_min_m,
        mc_samples=args.mc_samples,
        mc_endgame_turns=args.mc_endgame_turns,
        mc_two_step_k=args.mc_two_step_k,
        mc_two_step_samples=args.mc_two_step_samples,
        mc_two_step_weight=args.mc_two_step_weight,
        u1m2_dedicated=u1m2_dedicated,
        u1m2_horizon=args.u1m2_horizon,
        u1m2_end_full=args.u1m2_end_full,
        u1m2_target_ms=args.u1m2_target_ms,
        u1m2_prior_w=args.u1m2_prior_w,
    )
    encoded = source.encode("ascii")
    crlf_size = len(encoded) + encoded.count(b"\n")
    if crlf_size > SOURCE_LIMIT:
        parser.error(
            f"source is {len(encoded)} bytes ({crlf_size} bytes with CRLF), "
            f"over the {SOURCE_LIMIT}-byte limit"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(encoded)
    print(
        f"{args.output}: {len(encoded)} bytes ({len(encoded) / 1024:.2f} KiB), "
        f"crlf={crlf_size} bytes ({crlf_size / 1024:.2f} KiB), "
        f"crlf_headroom={SOURCE_LIMIT - crlf_size} bytes"
    )


if __name__ == "__main__":
    main()
