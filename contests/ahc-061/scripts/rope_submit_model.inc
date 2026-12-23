// Standalone CPU inference for the AHC061 token policy and critic.
inline float exact_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}
#if AHC_USE_AVX2
#define Y1(v) _mm256_set1_ps(v)
#define YF(a, b, c) _mm256_fmadd_ps(a, b, c)
#define YL(p) _mm256_loadu_ps(p)
#define YS(p, v) _mm256_storeu_ps(p, v)
#define YM(a, b) _mm256_mul_ps(a, b)
#define YA(a, b) _mm256_add_ps(a, b)
#define YX(a, b) _mm256_max_ps(a, b)
inline __m256 fast_exp_avx2(__m256 u) {
    __m256 ok = _mm256_cmp_ps(u, Y1(-80.0f), _CMP_GT_OQ);
    u = YX(u, Y1(-80.0f));
    const __m256 one = Y1(1.0f);
    __m256 kf = _mm256_round_ps(YM(u, Y1(1.4426950408889634f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = YF(kf, Y1(-0.6931471805599453f), u);
    __m256 ep = YF(YF(YF(YF(YF(YF(Y1(0.0013888889f), r, Y1(0.0083333333f)), r, Y1(0.0416666667f)), r, Y1(0.1666666667f)), r, Y1(0.5f)), r, one), r, one);
    __m256i p2 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127)), 23);
    return _mm256_and_ps(ok, YM(ep, _mm256_castsi256_ps(p2)));
}
inline __m256 fast_gelu_avx2(__m256 x) {
    const __m256 one = Y1(1.0f), sm = Y1(-0.0f);
    __m256 z = YM(x, Y1(0.7071067811865475244f)), az = _mm256_andnot_ps(sm, z);
    __m256 t = _mm256_div_ps(one, YF(Y1(0.3275911f), az, one));
    __m256 p = YM(YF(YF(YF(YF(Y1(1.061405429f), t, Y1(-1.453152027f)), t, Y1(1.421413741f)), t, Y1(-0.284496736f)), t, Y1(0.254829592f)), t);
    __m256 ez = fast_exp_avx2(YM(YM(az, az), Y1(-1.0f)));
    return YM(YM(Y1(0.5f), x), YA(one, _mm256_or_ps(_mm256_fnmadd_ps(p, ez, one), _mm256_and_ps(z, sm))));
}
#endif
#if defined(__x86_64__) && !defined(__APPLE__) && defined(__GNUC__) && !defined(__clang__)
#define AHC_HAS_RT512 1
static const bool g_has_avx512 =
    __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
#define A512 __attribute__((noinline, target("avx512f,avx512dq,avx512vl,fma")))
#define R __restrict__
#define Z1(v) _mm512_set1_ps(v)
#define ZF(a, b, c) _mm512_fmadd_ps(a, b, c)
#define ZL(p) _mm512_loadu_ps(p)
#define ZS(p, v) _mm512_storeu_ps(p, v)
#define ZM(a, b) _mm512_mul_ps(a, b)
#define ZA(a, b) _mm512_add_ps(a, b)
#define ZX(a, b) _mm512_max_ps(a, b)

__attribute__((always_inline, target("avx512f,avx512dq,avx512vl,fma")))
inline __m512 fast_exp_avx512(__m512 u) {
    __mmask16 ok = _mm512_cmp_ps_mask(u, Z1(-80.0f), _CMP_GT_OQ);
    u = ZX(u, Z1(-80.0f));
    const __m512 one = Z1(1.0f);
    __m512 kf = _mm512_roundscale_ps(ZM(u, Z1(1.4426950408889634f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = ZF(kf, Z1(-0.6931471805599453f), u);
    __m512 ep = ZF(ZF(ZF(ZF(ZF(ZF(Z1(0.0013888889f), r, Z1(0.0083333333f)), r, Z1(0.0416666667f)), r, Z1(0.1666666667f)), r, Z1(0.5f)), r, one), r, one);
    __m512i p2 = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(kf), _mm512_set1_epi32(127)), 23);
    return _mm512_maskz_mul_ps(ok, ep, _mm512_castsi512_ps(p2));
}

A512 void apply_gelu_avx512(float* R y, int n) {
    const __m512 one = Z1(1.0f), sm = Z1(-0.0f);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 x = ZL(y + i), z = ZM(x, Z1(0.7071067811865475244f)), az = _mm512_andnot_ps(sm, z);
        __m512 t = _mm512_div_ps(one, ZF(Z1(0.3275911f), az, one));
        __m512 p = ZM(ZF(ZF(ZF(ZF(Z1(1.061405429f), t, Z1(-1.453152027f)), t, Z1(1.421413741f)), t, Z1(-0.284496736f)), t, Z1(0.254829592f)), t);
        __m512 ez = fast_exp_avx512(ZM(ZM(az, az), Z1(-1.0f)));
        ZS(y + i, ZM(ZM(Z1(0.5f), x), ZA(one, _mm512_or_ps(_mm512_fnmadd_ps(p, ez, one), _mm512_and_ps(z, sm)))));
    }
    for (; i < n; ++i) y[i] = exact_gelu(y[i]);
}

A512 void softmax_rows_avx512_112(float* R sc, const float* R mb, int rows, float inv_sh) {
    const __m512 vs = Z1(inv_sh);
    const __m512 m0 = _mm512_load_ps(mb), m1 = _mm512_load_ps(mb + 16), m2 = _mm512_load_ps(mb + 32), m3 = _mm512_load_ps(mb + 48),
                 m4 = _mm512_load_ps(mb + 64), m5 = _mm512_load_ps(mb + 80), m6 = _mm512_load_ps(mb + 96);
    for (int r = 0; r < rows; ++r) {
        float* w = sc + size_t(r) * 112;
#define LX(i) __m512 x##i = ZA(ZL(w + (i) * 16), m##i)
        LX(0); LX(1); LX(2); LX(3); LX(4); LX(5); LX(6);
        __m512 pk = Z1(_mm512_reduce_max_ps(ZX(ZX(ZX(x0, x1), ZX(x2, x3)), ZX(ZX(x4, x5), x6))));
#define FE(i) __m512 e##i = fast_exp_avx512(ZM(_mm512_sub_ps(x##i, pk), vs))
        FE(0); FE(1); FE(2); FE(3); FE(4); FE(5); FE(6);
        __m512 iv = Z1(1.0f / _mm512_reduce_add_ps(ZA(ZA(ZA(e0, e1), ZA(e2, e3)), ZA(ZA(e4, e5), e6))));
#define SE(i) ZS(w + (i) * 16, ZM(e##i, iv))
        SE(0); SE(1); SE(2); SE(3); SE(4); SE(5); SE(6);
    }
}

A512 void gemm_wt_avx512(const float* R X, const float* R WT, const float* R bias,
                         float* R Y, int M, int K, int N_out) {
    alignas(64) static float wp_buf[256 * 32];
    const bool use_p = (K <= 256 && M >= 16);
    int n = 0;
    for (; n + 31 < N_out; n += 32) {
        const float* wb = WT + n; int ws = N_out;
        if (use_p) {
            for (int k = 0; k < K; ++k) {
                _mm512_store_ps(wp_buf + k * 32, ZL(WT + size_t(k) * N_out + n));
                _mm512_store_ps(wp_buf + k * 32 + 16, ZL(WT + size_t(k) * N_out + n + 16));
            }
            wb = wp_buf; ws = 32;
        }
        __m512 b0 = bias ? ZL(bias + n) : _mm512_setzero_ps(), b1 = bias ? ZL(bias + n + 16) : _mm512_setzero_ps();
        int m = 0;
        for (; m + 7 < M; m += 8) {
            const float *x0 = X + size_t(m) * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K, *x4 = x3 + K, *x5 = x4 + K, *x6 = x5 + K, *x7 = x6 + K;
            __m512 c00 = b0, c01 = b1, c10 = b0, c11 = b1, c20 = b0, c21 = b1, c30 = b0, c31 = b1,
                   c40 = b0, c41 = b1, c50 = b0, c51 = b1, c60 = b0, c61 = b1, c70 = b0, c71 = b1;
            const float* wp = wb;
#define ZSTEP2(i) { __m512 a = Z1(x##i[k]); c##i##0 = ZF(a, w0, c##i##0); c##i##1 = ZF(a, w1, c##i##1); }
            for (int k = 0; k < K; ++k, wp += ws) {
                __m512 w0 = ZL(wp), w1 = ZL(wp + 16);
                ZSTEP2(0) ZSTEP2(1) ZSTEP2(2) ZSTEP2(3) ZSTEP2(4) ZSTEP2(5) ZSTEP2(6) ZSTEP2(7)
            }
            float* y0 = Y + size_t(m) * N_out + n;
#define ZST2(i) ZS(y0 + i * N_out, c##i##0); ZS(y0 + i * N_out + 16, c##i##1)
            ZST2(0); ZST2(1); ZST2(2); ZST2(3); ZST2(4); ZST2(5); ZST2(6); ZST2(7);
        }
        for (; m < M; ++m) {
            const float* xm = X + size_t(m) * K;
            __m512 c0 = b0, c1 = b1; const float* wp = wb;
            for (int k = 0; k < K; ++k, wp += ws) { __m512 a = Z1(xm[k]); c0 = ZF(a, ZL(wp), c0); c1 = ZF(a, ZL(wp + 16), c1); }
            float* ym = Y + size_t(m) * N_out + n;
            ZS(ym, c0); ZS(ym + 16, c1);
        }
    }
    if (n < N_out) {
        const float* wb = WT + n; int ws = N_out;
        if (use_p) {
            for (int k = 0; k < K; ++k) _mm512_store_ps(wp_buf + k * 16, ZL(WT + size_t(k) * N_out + n));
            wb = wp_buf; ws = 16;
        }
        __m512 b0 = bias ? ZL(bias + n) : _mm512_setzero_ps();
        int m = 0;
        for (; m + 7 < M; m += 8) {
            const float *x0 = X + size_t(m) * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K, *x4 = x3 + K, *x5 = x4 + K, *x6 = x5 + K, *x7 = x6 + K;
            __m512 c0 = b0, c1 = b0, c2 = b0, c3 = b0, c4 = b0, c5 = b0, c6 = b0, c7 = b0;
            const float* wp = wb;
#define ZSTEP1(i) c##i = ZF(Z1(x##i[k]), w0, c##i)
            for (int k = 0; k < K; ++k, wp += ws) {
                __m512 w0 = ZL(wp);
                ZSTEP1(0); ZSTEP1(1); ZSTEP1(2); ZSTEP1(3); ZSTEP1(4); ZSTEP1(5); ZSTEP1(6); ZSTEP1(7);
            }
            float* y0 = Y + size_t(m) * N_out + n;
#define ZST1(i) ZS(y0 + i * N_out, c##i)
            ZST1(0); ZST1(1); ZST1(2); ZST1(3); ZST1(4); ZST1(5); ZST1(6); ZST1(7);
        }
        for (; m < M; ++m) {
            const float* xm = X + size_t(m) * K;
            __m512 c0 = b0; const float* wp = wb;
            for (int k = 0; k < K; ++k, wp += ws) c0 = ZF(Z1(xm[k]), ZL(wp), c0);
            ZS(Y + size_t(m) * N_out + n, c0);
        }
    }
}

A512 void layer_norm_avx512_64(float* R X, const float* R w, const float* R b, int M) {
    const __m512 w0 = ZL(w), w1 = ZL(w + 16), w2 = ZL(w + 32), w3 = ZL(w + 48);
    const __m512 b0 = ZL(b), b1 = ZL(b + 16), b2 = ZL(b + 32), b3 = ZL(b + 48);
    const float inv_c = 1.0f / 64.0f;
    for (int m = 0; m < M; ++m) {
        float* row = X + size_t(m) * 64;
        __m512 x0 = ZL(row), x1 = ZL(row + 16), x2 = ZL(row + 32), x3 = ZL(row + 48);
        __m512 vm = Z1(_mm512_reduce_add_ps(ZA(ZA(x0, x1), ZA(x2, x3))) * inv_c);
        __m512 d0 = _mm512_sub_ps(x0, vm), d1 = _mm512_sub_ps(x1, vm), d2 = _mm512_sub_ps(x2, vm), d3 = _mm512_sub_ps(x3, vm);
        __m512 v = ZF(d0, d0, ZF(d1, d1, ZF(d2, d2, ZM(d3, d3))));
        __m512 iv = Z1(1.0f / _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(_mm512_reduce_add_ps(v) * inv_c + 1e-5f))));
        ZS(row, ZF(ZM(d0, iv), w0, b0)); ZS(row + 16, ZF(ZM(d1, iv), w1, b1));
        ZS(row + 32, ZF(ZM(d2, iv), w2, b2)); ZS(row + 48, ZF(ZM(d3, iv), w3, b3));
    }
}
#else
#define AHC_HAS_RT512 0
#define R __restrict__
#endif

inline void apply_gelu_inplace(float* y, int n) {
#if AHC_HAS_RT512
    if (g_has_avx512) { apply_gelu_avx512(y, n); return; }
#endif
    int i = 0;
#if AHC_USE_AVX2
    for (; i + 7 < n; i += 8) YS(y + i, fast_gelu_avx2(YL(y + i)));
#endif
    for (; i < n; ++i) y[i] = exact_gelu(y[i]);
}

void gemm_wt(const float* R X, const float* R WT, const float* R bias,
             float* R Y, int M, int K, int N_out, bool = false, bool apply_gelu = false) {
#if AHC_HAS_RT512
    if (g_has_avx512 && (N_out & 15) == 0) {
        gemm_wt_avx512(X, WT, bias, Y, M, K, N_out);
        if (apply_gelu) apply_gelu_inplace(Y, M * N_out);
        return;
    }
#endif
#if AHC_USE_AVX2
    if ((N_out & 15) == 0) {
        alignas(32) static float wpanel[256 * 16];
        const bool use_panel = (K <= 256 && M >= 16);
        for (int n = 0; n < N_out; n += 16) {
            const float* wbase = WT + n; int wstride = N_out;
            if (use_panel) {
                for (int k = 0; k < K; ++k) {
                    _mm256_store_ps(wpanel + k * 16, YL(WT + size_t(k) * N_out + n));
                    _mm256_store_ps(wpanel + k * 16 + 8, YL(WT + size_t(k) * N_out + n + 8));
                }
                wbase = wpanel; wstride = 16;
            }
            __m256 b0 = bias ? YL(bias + n) : _mm256_setzero_ps(), b1 = bias ? YL(bias + n + 8) : _mm256_setzero_ps();
            int m = 0;
            for (; m + 5 < M; m += 6) {
                const float *x0 = X + size_t(m) * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K, *x4 = x3 + K, *x5 = x4 + K;
                __m256 c00 = b0, c01 = b1, c10 = b0, c11 = b1, c20 = b0, c21 = b1, c30 = b0, c31 = b1, c40 = b0, c41 = b1, c50 = b0, c51 = b1;
                const float* wp = wbase;
#define YSTEP(i) { __m256 a = Y1(x##i[k]); c##i##0 = YF(a, w0, c##i##0); c##i##1 = YF(a, w1, c##i##1); }
                for (int k = 0; k < K; ++k, wp += wstride) {
                    __m256 w0 = YL(wp), w1 = YL(wp + 8);
                    YSTEP(0) YSTEP(1) YSTEP(2) YSTEP(3) YSTEP(4) YSTEP(5)
                }
                float* y0 = Y + size_t(m) * N_out + n;
#define YST(i) YS(y0 + i * N_out, c##i##0); YS(y0 + i * N_out + 8, c##i##1)
                YST(0); YST(1); YST(2); YST(3); YST(4); YST(5);
            }
            for (; m < M; ++m) {
                const float* xm = X + size_t(m) * K;
                __m256 c0 = b0, c1 = b1; const float* wp = wbase;
                for (int k = 0; k < K; ++k, wp += wstride) { __m256 a = Y1(xm[k]); c0 = YF(a, YL(wp), c0); c1 = YF(a, YL(wp + 8), c1); }
                float* ym = Y + size_t(m) * N_out + n;
                YS(ym, c0); YS(ym + 8, c1);
            }
        }
        if (apply_gelu) apply_gelu_inplace(Y, M * N_out);
        return;
    }
#endif
    for (int m = 0; m < M; ++m) {
        const float* xm = X + size_t(m) * K;
        float* ym = Y + size_t(m) * N_out;
        for (int n = 0; n < N_out; ++n) ym[n] = bias ? bias[n] : 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = xm[k]; const float* wp = WT + size_t(k) * N_out;
            for (int n = 0; n < N_out; ++n) ym[n] += a * wp[n];
        }
    }
    if (apply_gelu) apply_gelu_inplace(Y, M * N_out);
}
#undef R

void layer_norm_inplace(float* X, const float* w, const float* b, int M, int C) {
#if AHC_HAS_RT512
    if (g_has_avx512 && C == 64) { layer_norm_avx512_64(X, w, b, M); return; }
#endif
    const float inv_c = 1.0f / static_cast<float>(C);
    for (int m = 0; m < M; ++m) {
        float* row = X + size_t(m) * C;
        float sum = 0.0f; for (int c = 0; c < C; ++c) sum += row[c];
        float mean = sum * inv_c, var = 0.0f;
        for (int c = 0; c < C; ++c) { float d = row[c] - mean; var += d * d; }
        float inv_std = 1.0f / sqrtf(var * inv_c + 1e-5f);
        for (int c = 0; c < C; ++c) row[c] = (row[c] - mean) * inv_std * w[c] + b[c];
    }
}

constexpr int WIDTH = MODEL_CHANNELS;
constexpr int HEADS = 2;
constexpr int HEAD_DIM = WIDTH / HEADS;
constexpr int TOKENS = HW + MAX_PLAYERS + 1;
constexpr int PAD_TOKENS = (TOKENS + 15) / 16 * 16;
constexpr int SPATIAL = 64;

using TensorMap = unordered_map<string, vector<float>>;

struct Linear {
    int inputs = 0;
    vector<float> weights, bias;

    Linear() = default;
    Linear(const TensorMap& tensors, const string& name, int in, int out)
        : inputs(in), weights(in * out), bias(out, 0.0f) {
        const auto& w = tensors.at(name + ".weight");
        if (w.size() != weights.size()) throw runtime_error("invalid linear weight shape");
        for (int i = 0; i < in; ++i)
            for (int o = 0; o < out; ++o) weights[i * out + o] = w[o * in + i];
        if (auto it = tensors.find(name + ".bias"); it != tensors.end()) bias = it->second;
    }

    void run(const float* x, float* y, int rows, bool gelu = false) const {
        gemm_wt(x, weights.data(), bias.data(), y, rows, inputs, static_cast<int>(bias.size()), false, gelu);
    }
};

struct Norm {
    vector<float> weight, bias;

    Norm() = default;
    Norm(const TensorMap& tensors, const string& name)
        : weight(tensors.at(name + ".weight")), bias(tensors.at(name + ".bias")) {}

    void run(float* x, int rows) const {
        layer_norm_inplace(x, weight.data(), bias.data(), rows, WIDTH);
    }
};

struct RotaryTable {
    float cosine[TOKENS][HEAD_DIM / 2]{}, sine[TOKENS][HEAD_DIM / 2]{};

    // PPO checkpoints store these otherwise fixed buffers in bfloat16.
    static float round_bfloat16(float x) {
        uint32_t bits;
        memcpy(&bits, &x, sizeof(bits));
        bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000u;
        memcpy(&x, &bits, sizeof(x));
        return x;
    }

    RotaryTable() {
        for (int token = 0; token < TOKENS; ++token) {
            for (int i = 0; i < HEAD_DIM / 2; ++i) {
                const int axis_size = HEAD_DIM / 4;
                const int coord = i < axis_size ? token / N : token % N;
                const float angle = token < HW ? coord * powf(10000.0f, -(i % axis_size) / float(axis_size)) : 0.0f;
                cosine[token][i] = round_bfloat16(cosf(angle));
                sine[token][i] = round_bfloat16(sinf(angle));
            }
        }
    }

    void rotate(const float* x, float* y, int token) const {
        for (int i = 0; i < HEAD_DIM / 2; ++i) {
            const float a = x[2 * i], b = x[2 * i + 1];
            y[2 * i] = a * cosine[token][i] - b * sine[token][i];
            y[2 * i + 1] = a * sine[token][i] + b * cosine[token][i];
        }
    }
};


struct TokenBlock {
    Norm attention_norm, ffn_norm;
    Linear qkv, output, ffn_in, ffn_out;

    TokenBlock(const TensorMap& tensors, const string& name)
        : attention_norm(tensors, name + ".attention_norm"),
          ffn_norm(tensors, name + ".ffn.0"),
          qkv(tensors, name + ".attention.qkv", WIDTH, 3 * WIDTH),
          output(tensors, name + ".attention.output", WIDTH, WIDTH),
          ffn_in(tensors, name + ".ffn.1", WIDTH, 2 * WIDTH),
          ffn_out(tensors, name + ".ffn.3", 2 * WIDTH, WIDTH) {}

    void run(float* x, const array<bool, TOKENS>& present, bool global_only) const {
        static const RotaryTable rotary;
        const int first = global_only ? TOKENS - 1 : 0;
        const int rows = TOKENS - first;
        float normed[TOKENS * WIDTH], projected[TOKENS * 3 * WIDTH], attention[TOKENS * WIDTH];
        copy_n(x, TOKENS * WIDTH, normed);
        attention_norm.run(normed, TOKENS);
        qkv.run(normed, projected, TOKENS);
        for (int h = 0; h < HEADS; ++h) {
            float q[TOKENS * HEAD_DIM], kt[HEAD_DIM * PAD_TOKENS]{}, v[PAD_TOKENS * HEAD_DIM]{};
            for (int t = 0; t < TOKENS; ++t) {
                const float* row = projected + t * 3 * WIDTH + h * HEAD_DIM;
                if (t >= first) rotary.rotate(row, q + (t - first) * HEAD_DIM, t);
                float k[HEAD_DIM];
                rotary.rotate(row + WIDTH, k, t);
                for (int d = 0; d < HEAD_DIM; ++d) kt[d * PAD_TOKENS + t] = k[d];
                copy_n(row + 2 * WIDTH, HEAD_DIM, v + t * HEAD_DIM);
            }

            float scores[TOKENS * PAD_TOKENS], context[TOKENS * HEAD_DIM];
            gemm_wt(q, kt, nullptr, scores, rows, HEAD_DIM, PAD_TOKENS);
            alignas(64) float mask_b[PAD_TOKENS];
            for (int t = 0; t < PAD_TOKENS; ++t) mask_b[t] = (t < TOKENS && present[t]) ? 0.0f : -1e9f;
            const float inv_sh = 1.0f / sqrtf(float(HEAD_DIM));
#if AHC_HAS_RT512
            if (g_has_avx512 && PAD_TOKENS == 112) {
                softmax_rows_avx512_112(scores, mask_b, rows, inv_sh);
            } else
#endif
#if AHC_USE_AVX2
            {
            const __m256 vs = Y1(inv_sh);
            for (int r = 0; r < rows; ++r) {
                float* w = scores + r * PAD_TOKENS;
                __m256 vp = Y1(-1e30f);
                for (int t = 0; t < PAD_TOKENS; t += 8) {
                    __m256 x = _mm256_add_ps(YL(w + t), _mm256_load_ps(mask_b + t));
                    YS(w + t, x);
                    vp = _mm256_max_ps(vp, x);
                }
                __m128 plo = _mm_max_ps(_mm256_castps256_ps128(vp), _mm256_extractf128_ps(vp, 1));
                plo = _mm_max_ps(plo, _mm_movehl_ps(plo, plo));
                __m256 pk = Y1(_mm_cvtss_f32(_mm_max_ss(plo, _mm_shuffle_ps(plo, plo, 1)))), vsum = _mm256_setzero_ps();
                for (int t = 0; t < PAD_TOKENS; t += 8) {
                    __m256 e = fast_exp_avx2(_mm256_mul_ps(_mm256_sub_ps(YL(w + t), pk), vs));
                    YS(w + t, e);
                    vsum = _mm256_add_ps(vsum, e);
                }
                __m128 slo = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
                slo = _mm_add_ps(slo, _mm_movehl_ps(slo, slo));
                __m256 iv = Y1(1.0f / _mm_cvtss_f32(_mm_add_ss(slo, _mm_shuffle_ps(slo, slo, 1))));
                for (int t = 0; t < PAD_TOKENS; t += 8) YS(w + t, _mm256_mul_ps(YL(w + t), iv));
            }
            }
#else
            {
            for (int r = 0; r < rows; ++r) {
                float* weights = scores + r * PAD_TOKENS;
                float peak = -INFINITY;
                for (int t = 0; t < TOKENS; ++t)
                    if (present[t]) peak = max(peak, weights[t]);
                float sum = 0.0f;
                for (int t = 0; t < TOKENS; ++t) {
                    weights[t] = present[t] ? expf((weights[t] - peak) * inv_sh) : 0.0f;
                    sum += weights[t];
                }
                fill(weights + TOKENS, weights + PAD_TOKENS, 0.0f);
                const float inv_sum = 1.0f / sum;
                for (int t = 0; t < TOKENS; ++t) weights[t] *= inv_sum;
            }
            }
#endif
            gemm_wt(scores, v, nullptr, context, rows, PAD_TOKENS, HEAD_DIM);
            for (int r = 0; r < rows; ++r)
                copy_n(context + r * HEAD_DIM, HEAD_DIM, attention + r * WIDTH + h * HEAD_DIM);
        }

        float* residual = x + first * WIDTH;
        output.run(attention, normed, rows);
        for (int i = 0; i < rows * WIDTH; ++i) {
            residual[i] += normed[i];
            normed[i] = residual[i];
        }
        ffn_norm.run(normed, rows);
        float hidden[TOKENS * 2 * WIDTH];
        ffn_in.run(normed, hidden, rows, true);
        ffn_out.run(hidden, normed, rows);
        for (int i = 0; i < rows * WIDTH; ++i) residual[i] += normed[i];
    }
};

struct Backbone {
    Linear cell, player, global, critic;
    vector<float> stem_weight, stem_weight_t, stem_bias, player_ids;
    vector<TokenBlock> blocks;
    Norm norm;

    Backbone(const TensorMap& tensors, const string& name, bool value)
        : cell(tensors, name + ".cell_encoder", SPATIAL, WIDTH),
          player(tensors, name + ".player_encoder", 10, WIDTH),
          global(tensors, name + ".global_encoder", 7, WIDTH),
          stem_weight(tensors.at(name + ".stem.weight")),
          stem_bias(tensors.at(name + ".stem.bias")),
          player_ids(tensors.at(name + ".player_ids")),
          norm(tensors, name + ".norm") {
        if (value) critic = Linear(tensors, name + ".critic_encoder", 5, WIDTH);
        stem_weight_t.resize(9 * WIDTH);
        for (int c = 0; c < WIDTH; ++c)
            for (int k = 0; k < 9; ++k) stem_weight_t[k * WIDTH + c] = stem_weight[c * 9 + k];
        for (int i = 0; i < MODEL_BLOCKS; ++i)
            blocks.emplace_back(tensors, name + ".blocks." + to_string(i));
    }

    void run(const vector<float>& p, const float* cf, float* tokens) const {
        array<bool, TOKENS> present{};
        fill_n(present.begin(), HW, true);
        present.back() = true;

        float spatial[HW * SPATIAL], cells[HW * WIDTH];
        for (int t = 0; t < HW; ++t) {
            float* dst = spatial + t * SPATIAL;
            for (int c = 0; c < 23; ++c) dst[c] = p[c * HW + t];
            dst[23] = p[PLANE_LEGAL_MASK * HW + t];
            for (int c = 24; c < SPATIAL; ++c) dst[c] = p[(PLANE_COMP_START + c - 24) * HW + t];
        }
        cell.run(spatial, cells, HW);
        for (int t = 0; t < HW; ++t) {
            alignas(32) float stem[WIDTH];
            copy_n(stem_bias.data(), WIDTH, stem);
            const int r0 = t / N, c0 = t % N;
            for (int dx = -1; dx <= 1; ++dx) {
                const int row = r0 + dx;
                if (row < 0 || row >= N) continue;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int col = c0 + dy;
                    if (col < 0 || col >= N) continue;
                    const float* src_c = cells + (row * N + col) * WIDTH;
                    const float* sw = stem_weight_t.data() + ((dx + 1) * 3 + dy + 1) * WIDTH;
#if AHC_USE_AVX2
                    for (int c = 0; c < WIDTH; c += 8)
                        _mm256_store_ps(stem + c, YF(YL(src_c + c), YL(sw + c), _mm256_load_ps(stem + c)));
#else
                    for (int c = 0; c < WIDTH; ++c) stem[c] += src_c[c] * sw[c];
#endif
                }
            }
#if AHC_USE_AVX2
            for (int c = 0; c < WIDTH; c += 8)
                YS(tokens + t * WIDTH + c, _mm256_add_ps(YL(cells + t * WIDTH + c), fast_gelu_avx2(YL(stem + c))));
#else
            for (int c = 0; c < WIDTH; ++c) tokens[t * WIDTH + c] = cells[t * WIDTH + c] + exact_gelu(stem[c]);
#endif
        }

        float player_features[MAX_PLAYERS * 10];
        for (int i = 0; i < MAX_PLAYERS; ++i) {
            const float* position = p.data() + (15 + i) * HW;
            present[HW + i] = any_of(position, position + HW, [](float v) { return v != 0.0f; });
            player_features[i * 10] = p[(PLANE_PLAYER_SCORE_START + i) * HW];
            for (int j = 0; j < 5; ++j)
                player_features[i * 10 + 1 + j] = p[(PLANE_ORACLE_PARAM_START + i * 5 + j) * HW];
            for (int j = 0; j < 4; ++j)
                player_features[i * 10 + 6 + j] = p[(PLANE_PLAYER_AGG_START + i * 4 + j) * HW];
        }
        float* players = tokens + HW * WIDTH;
        player.run(player_features, players, MAX_PLAYERS);
        for (int i = 0; i < MAX_PLAYERS * WIDTH; ++i) players[i] += player_ids[i];
        if (cf) {
            float params[MAX_PLAYERS * WIDTH];
            critic.run(cf, params, MAX_PLAYERS);
            for (int i = 0; i < MAX_PLAYERS * WIDTH; ++i) players[i] += params[i];
        }

        const float global_features[] = {p[23 * HW], p[24 * HW], p[25 * HW], p[26 * HW],
                                         p[27 * HW], p[120 * HW], p[121 * HW]};
        global.run(global_features, tokens + (TOKENS - 1) * WIDTH, 1);
        for (size_t i = 0; i < blocks.size(); ++i)
            blocks[i].run(tokens, present, cf && i + 1 == blocks.size());
        if (cf) norm.run(tokens + (TOKENS - 1) * WIDTH, 1);
        else norm.run(tokens, HW);
    }
};

struct PolicyHead {
    Linear query_in, query_out, key_in, key_out, relative;
    Norm query_norm, key_norm;
    vector<float> readout;
    float gain;

    explicit PolicyHead(const TensorMap& tensors)
        : query_in(tensors, "policy.head.query_mlp.0", 3 * WIDTH, 2 * WIDTH),
          query_out(tensors, "policy.head.query_mlp.2", 2 * WIDTH, WIDTH),
          key_in(tensors, "policy.head.key_mlp.0", WIDTH + ACTION_FEATURE_DIM, WIDTH),
          key_out(tensors, "policy.head.key_mlp.2", WIDTH, WIDTH),
          relative(tensors, "policy.head.rel_proj", WIDTH, WIDTH),
          query_norm(tensors, "policy.head.query_norm"),
          key_norm(tensors, "policy.head.key_norm"),
          readout(tensors.at("policy.head.readout.weight")),
          gain(tensors.at("policy.head.readout.output_gain")[0]) {}

    vector<float> run(const float* tokens, const vector<float>& p, const vector<float>& af) const {
        float pooled[3 * WIDTH]{}, query_hidden[2 * WIDTH], query[WIDTH];
        fill_n(pooled + WIDTH, WIDTH, -INFINITY);
        for (int t = 0; t < HW; ++t) {
            for (int c = 0; c < WIDTH; ++c) {
                const float x = tokens[t * WIDTH + c];
                pooled[c] += x;
                pooled[WIDTH + c] = max(pooled[WIDTH + c], x);
                pooled[2 * WIDTH + c] += p[15 * HW + t] * x;
            }
        }
        for (int c = 0; c < WIDTH; ++c) pooled[c] /= HW;
        query_in.run(pooled, query_hidden, 1, true);
        query_out.run(query_hidden, query, 1);
        query_norm.run(query, 1);

        int legal[HW], count = 0;
        float input[HW * (WIDTH + ACTION_FEATURE_DIM)];
        for (int t = 0; t < HW; ++t) {
            bool allowed = false;
            for (int c = 4; c < 9; ++c) allowed |= af[c * HW + t] != 0.0f;
            if (!allowed) continue;
            float* dst = input + count * (WIDTH + ACTION_FEATURE_DIM);
            copy_n(tokens + t * WIDTH, WIDTH, dst);
            for (int c = 0; c < ACTION_FEATURE_DIM; ++c) dst[WIDTH + c] = af[c * HW + t];
            legal[count++] = t;
        }
        float hidden[HW * WIDTH], keys[HW * WIDTH], centered[HW * WIDTH], mean[WIDTH]{};
        key_in.run(input, hidden, count, true);
        key_out.run(hidden, keys, count);
        for (int r = 0; r < count; ++r)
            for (int c = 0; c < WIDTH; ++c) mean[c] += keys[r * WIDTH + c];
        for (float& x : mean) x /= max(1, count);
        for (int r = 0; r < count; ++r)
            for (int c = 0; c < WIDTH; ++c) centered[r * WIDTH + c] = keys[r * WIDTH + c] - mean[c];
        relative.run(centered, hidden, count);
        for (int i = 0; i < count * WIDTH; ++i) keys[i] += hidden[i];
        key_norm.run(keys, count);

        vector<float> logits(HW, -INFINITY);
        for (int r = 0; r < count; ++r) {
            const float* key = keys + r * WIDTH;
            logits[legal[r]] = inner_product(key, key + WIDTH, query, 0.0f) / sqrtf(float(WIDTH))
                + gain * inner_product(key, key + WIDTH, readout.begin(), 0.0f);
        }
        return logits;
    }
};

vector<unsigned char> maybe_huff_decode(const vector<unsigned char>& src) {
    if (src.size() < 264 || src[0] != 'H' || src[1] != 'F' || src[2] != '1' || src[3] != 0) return src;
    uint32_t out_len = 0;
    memcpy(&out_len, src.data() + 4, 4);
    const unsigned char* lens = src.data() + 8;
    constexpr int MAX_BITS = 15;
    vector<uint16_t> lut(1u << MAX_BITS, 0);
    uint32_t code = 0;
    for (int len = 1; len <= MAX_BITS; ++len) {
        for (int s = 0; s < 256; ++s) {
            if (lens[s] == len) {
                uint32_t base = code << (MAX_BITS - len);
                uint32_t fill = 1u << (MAX_BITS - len);
                uint16_t entry = static_cast<uint16_t>((s << 4) | len);
                for (uint32_t k = 0; k < fill; ++k) lut[base + k] = entry;
                ++code;
            }
        }
        code <<= 1;
    }
    vector<unsigned char> out;
    out.reserve(out_len);
    uint64_t buf = 0;
    int nbits = 0;
    size_t pos = 264;
    while (out.size() < out_len) {
        while (nbits < MAX_BITS && pos < src.size()) {
            buf = (buf << 8) | src[pos++];
            nbits += 8;
        }
        uint32_t peek = static_cast<uint32_t>((buf >> (nbits - MAX_BITS)) & ((1u << MAX_BITS) - 1));
        uint16_t e = lut[peek];
        out.push_back(static_cast<unsigned char>(e >> 4));
        nbits -= (e & 15);
    }
    return out;
}

TensorMap read_tensors(const vector<unsigned char>& raw_blob) {
    const vector<unsigned char> blob = maybe_huff_decode(raw_blob);
    TensorMap tensors;
    size_t offset = 0;
    auto read = [&](auto& output) {
        if (offset + sizeof(output) > blob.size()) throw runtime_error("truncated RoPE weights");
        memcpy(&output, blob.data() + offset, sizeof(output));
        offset += sizeof(output);
    };
    auto half = [&] {
        uint16_t bits;
        read(bits);
        return fp16_to_fp32(bits);
    };
    while (offset < blob.size()) {
        uint8_t size;
        uint16_t rows, cols;
        read(size);
        if (offset + size > blob.size()) throw runtime_error("truncated RoPE tensor name");
        string name(reinterpret_cast<const char*>(blob.data() + offset), size);
        offset += size;
        read(rows);
        read(cols);
        auto& values = tensors[name];
        if (cols == 0) {
            values.resize(rows);
            for (auto& x : values) read(x);
        } else {
            values.resize(size_t(rows) * cols);
            for (int r = 0; r < rows; ++r) {
                const float scale = half();
                for (int c = 0; c < cols; ++c) {
                    int8_t code;
                    read(code);
                    values[r * cols + c] = scale * code;
                }
            }
        }
    }
    return tensors;
}

struct PurePolicyValueModel {
    Backbone policy, value;
    PolicyHead policy_head;
    Linear value_hidden, value_out;
    vector<float> mean, invstd;
    TensorMap u1m2_tensors;

    explicit PurePolicyValueModel(const vector<unsigned char>& blob)
        : PurePolicyValueModel(read_tensors(blob)) {}

    explicit PurePolicyValueModel(const TensorMap& tensors)
        : policy(tensors, "policy.backbone", false), value(tensors, "value.backbone", true),
          policy_head(tensors), value_hidden(tensors, "value.head.0", WIDTH, WIDTH),
          value_out(tensors, "value.head.2", WIDTH, 1),
          mean(tensors.at("obs_mean")), invstd(tensors.at("obs_invstd")) {
        for (const auto& [k, v] : tensors) {
            if (k.size() >= 2 && k[0] == 'u' && k[1] == '1') u1m2_tensors.emplace(k, v);
        }
    }

    void normalize(vector<float>& p) const {
        for (int c = 0; c < NUM_PLANES; ++c)
            for (int t = 0; t < HW; ++t) p[c * HW + t] = (p[c * HW + t] - mean[c]) * invstd[c];
    }

    vector<float> forward_policy(vector<float>& p, const vector<float>& af) const {
        normalize(p);
        float tokens[TOKENS * WIDTH];
        policy.run(p, nullptr, tokens);
        return policy_head.run(tokens, p, af);
    }

    float forward_value(vector<float>& p, const array<float, MAX_PLAYERS * 5>& cf) const {
        normalize(p);
        float tokens[TOKENS * WIDTH], hidden[WIDTH], result;
        value.run(p, cf.data(), tokens);
        value_hidden.run(tokens + (TOKENS - 1) * WIDTH, hidden, 1, true);
        value_out.run(hidden, &result, 1);
        return result;
    }
};
