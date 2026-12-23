"""Export an AHC061 ch64blocks4 RoPE checkpoint as a single-file C++ submission."""

from __future__ import annotations

import argparse
import heapq
import math
import re
import struct
import sys
from collections import Counter
from pathlib import Path

import torch

from ahcrl.contests.ahc061.train_ppo import create_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_pure_cpp_search import _compact_cpp, render_pure_cpp_search  # noqa: E402
from export_torchscript_submit import base91_encode  # noqa: E402

SOURCE_LIMIT = 512 * 1024
SCRIPTS = Path(__file__).resolve().parent
HUFF_MAX_BITS = 15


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
        # Enforce max code length <= HUFF_MAX_BITS via Kraft redistribution.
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
                "SEARCH_TWO_STEP_CHILD_PW",
                "SEARCH_TWO_STEP_WEIGHT",
                "SEARCH_ENDGAME_TURNS",
                "SEARCH_ENDGAME_BEAM",
                "SEARCH_ENDGAME_VALUE_PRUNE",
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
    reward_std: float,
    time_limit_ms: int,
    *,
    reward_std_table: list[float] | None = None,
    pf_particles: int = 64,
    m8_pf_particles: int = 0,
    child_pf_particles: int = 0,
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
    m2_exact_last2: bool = False,
    mc_min_u: int = 0,
    mc_min_m: int = 0,
    mc_samples: int = 0,
    mc_endgame_turns: int = 3,
    mc_two_step_k: int = 2,
    mc_two_step_samples: int = 2,
    mc_two_step_weight: float = 0.5,
    u1m2_dedicated: bool = False,
    u1m2_horizon: int = 14,
    u1m2_end_full: int = 18,
    u1m2_target_ms: float = 1855.0,
    u1m2_prior_w: float = 12.0,
    compress_weights: bool = True,
) -> str:
    payload = huffman_compress(weights) if compress_weights else weights
    if compress_weights and huffman_decompress(payload) != weights:
        raise RuntimeError("Huffman round-trip verification failed")

    # Reuse the existing AVX2 kernels, game implementation, feature encoder and protocol.
    cpp = render_pure_cpp_search(
        base91_encode(payload),
        checkpoint_name="",
        packed_size=len(payload),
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
    replace(
        "inline float exact_gelu",
        "struct SplitMix64",
        _compact_cpp((SCRIPTS / "rope_submit_model.inc").read_text()),
    )
    # Exact speedups for ParticleFilterSmc: multiply-only update, fast squaring, CandSummary cache.
    cpp = cpp.replace(
        "vector<double> logs(particles.size());\n"
        "double max_log = -numeric_limits<double>::infinity();\n"
        "for (size_t i = 0; i < particles.size(); ++i) {",
        "double sum = 0.0;\nfor (size_t i = 0; i < particles.size(); ++i) {",
        1,
    )
    cpp = cpp.replace(
        "double lw = log(max(weights[i], 1e-300)) + log(max(prob, 1e-300));\n"
        "if (lw > max_log) max_log = lw;\n"
        "logs[i] = lw;\n"
        "}\n"
        "double sum = 0.0;\n"
        "for (size_t i = 0; i < weights.size(); ++i) {\n"
        "weights[i] = exp(logs[i] - max_log);\n"
        "sum += weights[i];\n"
        "}",
        "double nw = weights[i] * max(prob, 1e-300);\nweights[i] = nw;\nsum += nw;\n}",
        1,
    )
    for field in ("wa", "wb", "wc", "wd", "eps"):
        cpp = cpp.replace(
            f"pow(particles[i].{field} - m.{field}, 2)",
            f"(particles[i].{field} - m.{field}) * (particles[i].{field} - m.{field})",
        )
    cpp = cpp.replace(
        "SplitMix64 rng;",
        "SplitMix64 rng;\n"
        "mutable bool cache_valid = false;\n"
        "mutable int cache_mv[4]{}, cache_tc[5]{}, cache_max_p = -1;\n"
        "mutable double cache_eps = 0.0, cache_tb[5]{};",
        1,
    )
    cpp = cpp.replace(
        "void update(const State& st, int player, pair<int, int> observed) {",
        "void update(const State& st, int player, pair<int, int> observed) {\ncache_valid = false;",
        1,
    )
    cpp = cpp.replace(
        "int n_total = static_cast<int>(particles.size());\n"
        "int stride = (max_p > 0 && max_p < n_total) ? max(1, n_total / max_p) : 1;\n"
        "double w_used = 0.0, eps_w_sum = 0.0;\n"
        "double type_bonus[5] = {0, 0, 0, 0, 0};",
        "double base = 0.0;\n"
        "double type_bonus[5] = {0, 0, 0, 0, 0};\n"
        "if (cache_valid && cache_max_p == max_p"
        " && memcmp(cache_mv, cs.max_val, sizeof(cache_mv)) == 0"
        " && memcmp(cache_tc, cs.type_cnt, sizeof(cache_tc)) == 0) {\n"
        "base = cache_eps / static_cast<double>(cs.nc);\n"
        "memcpy(type_bonus, cache_tb, sizeof(type_bonus));\n"
        "} else {\n"
        "int n_total = static_cast<int>(particles.size());\n"
        "int stride = (max_p > 0 && max_p < n_total) ? max(1, n_total / max_p) : 1;\n"
        "double w_used = 0.0, eps_w_sum = 0.0;",
        1,
    )
    cpp = cpp.replace(
        "double inv_w = w_used > 0.0 ? (1.0 / w_used) : 1.0;\n"
        "double base = eps_w_sum * inv_w / static_cast<double>(cs.nc);\n"
        "for (int t = 0; t < 5; ++t) type_bonus[t] *= inv_w;",
        "double inv_w = w_used > 0.0 ? (1.0 / w_used) : 1.0;\n"
        "double eps_m = eps_w_sum * inv_w;\n"
        "base = eps_m / static_cast<double>(cs.nc);\n"
        "for (int t = 0; t < 5; ++t) { type_bonus[t] *= inv_w; cache_tb[t] = type_bonus[t]; }\n"
        "cache_valid = true; cache_max_p = max_p;\n"
        "memcpy(cache_mv, cs.max_val, sizeof(cache_mv));\n"
        "memcpy(cache_tc, cs.type_cnt, sizeof(cache_tc));\n"
        "cache_eps = eps_m;\n"
        "}",
        1,
    )
    eg_val_prune = "true" if endgame_value_prune else "false"
    m2_last2 = "true" if m2_exact_last2 else "false"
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
        f"constexpr bool SEARCH_M2_EXACT_LAST2 = {m2_last2};\n"
        f"constexpr int SEARCH_CHILD_PF_PARTICLES = {child_pf_particles};\n"
    )
    if mc_samples > 0:
        extra_constants += (
            "#define AHC061_MC_HYB 1\n"
            f"constexpr int SEARCH_MC_MIN_U = {mc_min_u};\n"
            f"constexpr int SEARCH_MC_MIN_M = {mc_min_m};\n"
            f"constexpr int SEARCH_MC_SAMPLES = {mc_samples};\n"
            f"constexpr int SEARCH_MC_ENDGAME_TURNS = {mc_endgame_turns};\n"
            f"constexpr int SEARCH_MC_TWO_STEP_K = {mc_two_step_k};\n"
            f"constexpr int SEARCH_MC_TWO_STEP_SAMPLES = {mc_two_step_samples};\n"
            f"constexpr double SEARCH_MC_TWO_STEP_WEIGHT = {mc_two_step_weight};\n"
        )
    if u1m2_dedicated:
        extra_constants += (
            "#define AHC061_U1M2_DEDICATED 1\n"
            f"constexpr int SEARCH_U1M2_HORIZON = {u1m2_horizon};\n"
            f"constexpr int SEARCH_U1M2_END_FULL = {u1m2_end_full};\n"
            f"constexpr double SEARCH_U1M2_TARGET_MS = {u1m2_target_ms};\n"
            f"constexpr double SEARCH_U1M2_PRIOR_W = {u1m2_prior_w};\n"
        )
    if m8_pf_particles > 0:
        cpp = cpp.replace(
            "pfilters.emplace_back(PF_PARTICLES,",
            f"pfilters.emplace_back(st.m == 8 ? {m8_pf_particles} : PF_PARTICLES,",
            1,
        )
    replace("inline pair<int, int> d4_coord", "double official_score_f64", extra_constants)
    search_inc = _compact_cpp((SCRIPTS / "rope_submit_search.inc").read_text())
    if policy_tta == 1 and value_tta in (1, 2):
        d0 = search_inc.index("inline pair<int, int> d4_coord")
        d1 = search_inc.index("vector<ParticleFilterSmc> compact_filters")
        orient_fn = (
            "float forward_value_orient(const PurePolicyValueModel& m,vector<float>& p,"
            "const array<float,MAX_PLAYERS*5>& cf,pair<int,int> pos0,bool rot){"
            "++g_stats.value;double t0=elapsed_ms();float v;"
            "if(!rot){v=m.forward_value(p,cf);}else{vector<float> r=p;"
            "for(int c=0;c<NUM_PLANES;++c)reverse(r.begin()+c*HW,r.begin()+(c+1)*HW);"
            "memcpy(&r[PLANE_X_NORM*HW],&p[PLANE_X_NORM*HW],sizeof(float)*HW);"
            "memcpy(&r[PLANE_Y_NORM*HW],&p[PLANE_Y_NORM*HW],sizeof(float)*HW);"
            "fill_n(&r[PLANE_POS0_X_NORM*HW],HW,float(N-1-pos0.first)/9.0f);"
            "fill_n(&r[PLANE_POS0_Y_NORM*HW],HW,float(N-1-pos0.second)/9.0f);"
            "v=m.forward_value(r,cf);}g_stats.nn_ms+=elapsed_ms()-t0;return v;}\n"
        )
        pol_fn = (
            "vector<float> forward_policy_tta(const PurePolicyValueModel& m,vector<float>& p,"
            "const vector<float>& a,const vector<pair<int,int>>&,pair<int,int>){"
            "++g_stats.policy;double t0=elapsed_ms();auto r=m.forward_policy(p,a);"
            "g_stats.nn_ms+=elapsed_ms()-t0;return r;}\n"
        )
        if value_tta == 1 and mc_samples == 0:
            simple_tta = (
                pol_fn
                + "float forward_value_orient(const PurePolicyValueModel& m,vector<float>& p,"
                "const array<float,MAX_PLAYERS*5>& cf,pair<int,int>,bool){"
                "++g_stats.value;double t0=elapsed_ms();float v=m.forward_value(p,cf);"
                "g_stats.nn_ms+=elapsed_ms()-t0;return v;}\n"
                "float forward_value_tta(const PurePolicyValueModel& m,vector<float>& p,"
                "const array<float,MAX_PLAYERS*5>& cf,pair<int,int> pos0){"
                "return forward_value_orient(m,p,cf,pos0,false);}\n"
            )
        elif value_tta == 1:
            simple_tta = (
                pol_fn
                + orient_fn
                + "float forward_value_tta(const PurePolicyValueModel& m,vector<float>& p,"
                "const array<float,MAX_PLAYERS*5>& cf,pair<int,int> pos0){"
                "return forward_value_orient(m,p,cf,pos0,false);}\n"
            )
        else:
            simple_tta = (
                pol_fn
                + orient_fn
                + "float forward_value_tta(const PurePolicyValueModel& m,vector<float>& p,"
                "const array<float,MAX_PLAYERS*5>& cf,pair<int,int> pos0){"
                "float v1=forward_value_orient(m,p,cf,pos0,true);"
                "float v0=forward_value_orient(m,p,cf,pos0,false);"
                "return 0.5f*(v0+v1);}\n"
            )
        search_inc = search_inc[:d0] + simple_tta + search_inc[d1:]
    if mc_samples == 0:
        mc0 = search_inc.index("#ifdef AHC061_MC_HYB\nPII mc_hyb_search(")
        mc1 = search_inc.index("PII choose_action(")
        search_inc = search_inc[:mc0] + search_inc[mc1:]
    if u1m2_dedicated:
        u1m2_inc = _compact_cpp((SCRIPTS / "u1m2_search.inc").read_text())
        m2_pos = search_inc.index("vector<pair<double, pair<int, int>>> m2_top_opp_moves")
        search_inc = search_inc[:m2_pos] + u1m2_inc + search_inc[m2_pos:]

    replace("pair<int, int> choose_action", "int main()", search_inc + "}\n")
    cpp = cpp.replace(
        "int main() {\n",
        "int main() {\n"
        "#if AHC_USE_AVX2\n"
        "_MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);\n"
        "_MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);\n"
        "#endif\n",
        1,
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
    raw_bytes = cpp.encode("ascii")
    if len(raw_bytes) + raw_bytes.count(b"\n") > SOURCE_LIMIT:
        cpp = _minify_cpp(cpp)
    return cpp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-limit-ms", type=int, default=1600)
    parser.add_argument("--pf-particles", type=int, default=64)
    parser.add_argument("--m8-pf-particles", type=int, default=0)
    parser.add_argument("--child-pf-particles", type=int, default=0)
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
    parser.add_argument("--m2-exact-last2", action="store_true")
    parser.add_argument("--mc-min-u", type=int, default=0)
    parser.add_argument("--mc-min-m", type=int, default=0)
    parser.add_argument("--mc-samples", type=int, default=0)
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
    parser.add_argument("--no-compress", action="store_true")
    args = parser.parse_args()
    if args.two_step_k >= 2 and args.top_k < 2:
        parser.error("--two-step-k >= 2 requires --top-k >= 2")
    if args.m8_pf_particles < 0:
        parser.error("--m8-pf-particles must be >= 0")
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
    tensor_items: list[tuple[str, torch.Tensor]] = [
        *model.named_parameters(),
        ("obs_mean", mean.flatten()),
        ("obs_invstd", invstd.flatten()),
    ]
    u1m2_dedicated = args.u1m2_valnet is not None and args.u1m2_polnet is not None
    if args.u1m2_valnet is not None and args.u1m2_polnet is not None:
        val_sd = torch.load(args.u1m2_valnet, map_location="cpu", weights_only=False)
        pol_sd = torch.load(args.u1m2_polnet, map_location="cpu", weights_only=False)
        for name, tensor in val_sd.items():
            tensor_items.append((name, tensor))
        for name, tensor in pol_sd.items():
            tensor_items.append((name, tensor))
    weights = b"".join(pack_tensor(name, tensor) for name, tensor in tensor_items)

    source = render(
        weights,
        config.gamma,
        reward_std,
        args.time_limit_ms,
        reward_std_table=reward_std_table,
        pf_particles=args.pf_particles,
        m8_pf_particles=args.m8_pf_particles,
        child_pf_particles=args.child_pf_particles,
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
        compress_weights=not args.no_compress,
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
