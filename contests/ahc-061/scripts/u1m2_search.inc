namespace u1m2 {
using BB = unsigned __int128;
constexpr BB bit(int i) { return BB(1) << i; }
constexpr int NF = 64, VH1 = 48, VH2 = 24, PG = 16, PC = 16, PH = 24, PROWS = 96;
constexpr int TREE_CAP = 32768, TREE_SLOTS = 65536, K_TREE = 8, TREE_DEPTH = 4, TREE_THRESH = 5;

struct ValNet {
    alignas(32) float w1[NF][VH1]{}, b1[VH1]{}, w2[VH1][VH2]{}, b2[VH2]{}, w3[VH2]{};
    float b3 = 0.0f;

    void load(const TensorMap& ts) {
        const auto &mn = ts.at("u1m2.mean"), &iv = ts.at("u1m2.inv");
        const auto &t1w = ts.at("u1m2.l1.w"), &t1b = ts.at("u1m2.l1.b");
        const auto &t2w = ts.at("u1m2.l2.w"), &t2b = ts.at("u1m2.l2.b");
        const auto &t3w = ts.at("u1m2.l3.w"), &t3b = ts.at("u1m2.l3.b");
        for (int o = 0; o < VH1; ++o) {
            float bias = t1b[o];
            for (int i = 0; i < NF; ++i) {
                float we = t1w[o * NF + i] * iv[i];
                w1[i][o] = we; bias -= we * mn[i];
            }
            b1[o] = bias;
        }
        for (int o = 0; o < VH2; ++o) {
            b2[o] = t2b[o];
            for (int i = 0; i < VH1; ++i) w2[i][o] = t2w[o * VH1 + i];
        }
        constexpr float cw[4] = {0.15f, 0.25f, 0.25f, 0.35f};
        b3 = 0.0f;
        for (int h = 0; h < 4; ++h) b3 += cw[h] * t3b[h];
        for (int i = 0; i < VH2; ++i) {
            float s = 0.0f;
            for (int h = 0; h < 4; ++h) s += cw[h] * t3w[h * VH2 + i];
            w3[i] = s;
        }
    }

    inline float run(const float* x) const {
        alignas(32) float h1[VH1];
#ifdef __AVX2__
        __m256 a0 = _mm256_load_ps(b1), a1 = _mm256_load_ps(b1 + 8), a2 = _mm256_load_ps(b1 + 16);
        __m256 a3 = _mm256_load_ps(b1 + 24), a4 = _mm256_load_ps(b1 + 32), a5 = _mm256_load_ps(b1 + 40);
        for (int i = 0; i < NF; ++i) {
            __m256 xi = _mm256_set1_ps(x[i]);
            a0 = _mm256_fmadd_ps(xi, _mm256_load_ps(w1[i]), a0);
            a1 = _mm256_fmadd_ps(xi, _mm256_load_ps(w1[i] + 8), a1);
            a2 = _mm256_fmadd_ps(xi, _mm256_load_ps(w1[i] + 16), a2);
            a3 = _mm256_fmadd_ps(xi, _mm256_load_ps(w1[i] + 24), a3);
            a4 = _mm256_fmadd_ps(xi, _mm256_load_ps(w1[i] + 32), a4);
            a5 = _mm256_fmadd_ps(xi, _mm256_load_ps(w1[i] + 40), a5);
        }
        __m256 z = _mm256_setzero_ps();
        _mm256_store_ps(h1, _mm256_max_ps(a0, z)); _mm256_store_ps(h1 + 8, _mm256_max_ps(a1, z));
        _mm256_store_ps(h1 + 16, _mm256_max_ps(a2, z)); _mm256_store_ps(h1 + 24, _mm256_max_ps(a3, z));
        _mm256_store_ps(h1 + 32, _mm256_max_ps(a4, z)); _mm256_store_ps(h1 + 40, _mm256_max_ps(a5, z));
        __m256 c0 = _mm256_load_ps(b2), c1 = _mm256_load_ps(b2 + 8), c2 = _mm256_load_ps(b2 + 16);
        for (int i = 0; i < VH1; ++i) {
            __m256 hi = _mm256_set1_ps(h1[i]);
            c0 = _mm256_fmadd_ps(hi, _mm256_load_ps(w2[i]), c0);
            c1 = _mm256_fmadd_ps(hi, _mm256_load_ps(w2[i] + 8), c1);
            c2 = _mm256_fmadd_ps(hi, _mm256_load_ps(w2[i] + 16), c2);
        }
        __m256 d = _mm256_fmadd_ps(_mm256_max_ps(c0, z), _mm256_load_ps(w3),
                   _mm256_fmadd_ps(_mm256_max_ps(c1, z), _mm256_load_ps(w3 + 8),
                                   _mm256_mul_ps(_mm256_max_ps(c2, z), _mm256_load_ps(w3 + 16))));
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(d), _mm256_extractf128_ps(d, 1));
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        return b3 + _mm_cvtss_f32(_mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1)));
#else
        alignas(32) float h2[VH2];
        for (int o = 0; o < VH1; ++o) h1[o] = b1[o];
        for (int i = 0; i < NF; ++i) for (int o = 0; o < VH1; ++o) h1[o] += x[i] * w1[i][o];
        for (int o = 0; o < VH1; ++o) if (h1[o] < 0.0f) h1[o] = 0.0f;
        for (int o = 0; o < VH2; ++o) h2[o] = b2[o];
        for (int i = 0; i < VH1; ++i) for (int o = 0; o < VH2; ++o) h2[o] += h1[i] * w2[i][o];
        float res = b3;
        for (int o = 0; o < VH2; ++o) if (h2[o] > 0.0f) res += h2[o] * w3[o];
        return res;
#endif
    }
};

struct PolNet {
    alignas(32) float wg[PG][PH]{}, wc[PC][PH]{}, ws[PROWS][PH]{}, bias[PH]{}, wo[PH]{};
    alignas(32) float pts[PROWS][HW]{};

    void load(const TensorMap& ts) {
        const auto &gm = ts.at("u1p.gm"), &gi = ts.at("u1p.gi"), &cm = ts.at("u1p.cm"), &ci = ts.at("u1p.ci");
        const auto &twg = ts.at("u1p.wg"), &tb = ts.at("u1p.b"), &twc = ts.at("u1p.wc"), &tws = ts.at("u1p.ws"), &two = ts.at("u1p.wo");
        for (int o = 0; o < PH; ++o) {
            float b = tb[o];
            for (int i = 0; i < PG; ++i) { float w = twg[o * PG + i] * gi[i]; wg[i][o] = w; b -= w * gm[i]; }
            for (int i = 0; i < PC; ++i) { float w = twc[o * PC + i] * ci[i]; wc[i][o] = w; b -= w * cm[i]; }
            bias[o] = b; wo[o] = two[o];
        }
        for (int r = 0; r < PROWS; ++r) for (int o = 0; o < PH; ++o) ws[r][o] = tws[r * PH + o];
    }

    inline float dot_relu(const float* bx, const float* sr) const {
#ifdef __AVX2__
        __m256 z = _mm256_setzero_ps();
        __m256 a0 = _mm256_max_ps(_mm256_add_ps(_mm256_load_ps(bx), _mm256_load_ps(sr)), z);
        __m256 a1 = _mm256_max_ps(_mm256_add_ps(_mm256_load_ps(bx + 8), _mm256_load_ps(sr + 8)), z);
        __m256 a2 = _mm256_max_ps(_mm256_add_ps(_mm256_load_ps(bx + 16), _mm256_load_ps(sr + 16)), z);
        __m256 d = _mm256_fmadd_ps(a0, _mm256_load_ps(wo),
                   _mm256_fmadd_ps(a1, _mm256_load_ps(wo + 8), _mm256_mul_ps(a2, _mm256_load_ps(wo + 16))));
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(d), _mm256_extractf128_ps(d, 1));
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        return _mm_cvtss_f32(_mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1)));
#else
        float s = 0.0f;
        for (int o = 0; o < PH; ++o) { float v = bx[o] + sr[o]; if (v > 0.0f) s += v * wo[o]; }
        return s;
#endif
    }
};

inline int pop_lsb(BB& b) {
    uint64_t lo = uint64_t(b);
    int i = lo ? __builtin_ctzll(lo) : 64 + __builtin_ctzll(uint64_t(b >> 64));
    b &= b - 1;
    return i;
}
inline int popcnt(BB b) { return __builtin_popcountll(uint64_t(b)) + __builtin_popcountll(uint64_t(b >> 64)); }

struct Globals {
    bool ready = false;
    BB all100 = 0, not_l = 0, not_r = 0, adj[HW]{};
    int V[HW]{}, deg[HW]{}, vsum[13][256]{};
    float v_max = 0, v_std = 0, v_q90 = 0, v_q50 = 0;
    int8_t manh[HW][HW]{};
    ValNet vn;
    PolNet pn;

    void init(const State& st, const TensorMap& ts) {
        if (ready) return;
        ready = true;
        all100 = (BB(1) << HW) - 1;
        double s1 = 0, s2 = 0; int mx = 0, sv[HW];
        for (int r = 0; r < N; ++r) for (int c = 0; c < N; ++c) {
            int i = r * N + c;
            V[i] = sv[i] = st.values[r][c];
            mx = max(mx, V[i]); s1 += V[i]; s2 += double(V[i]) * V[i];
            if (c > 0) not_l |= bit(i);
            if (c < N - 1) not_r |= bit(i);
            BB a = 0;
            if (r > 0) a |= bit(i - N);
            if (r + 1 < N) a |= bit(i + N);
            if (c > 0) a |= bit(i - 1);
            if (c + 1 < N) a |= bit(i + 1);
            adj[i] = a; deg[i] = popcnt(a);
        }
        sort(sv, sv + HW);
        v_max = float(mx); v_q90 = float(sv[90]); v_q50 = float(sv[50]);
        double mu = s1 / HW; v_std = float(sqrt(max(0.0, s2 / HW - mu * mu)));
        for (int i = 0; i < HW; ++i) for (int j = 0; j < HW; ++j)
            manh[i][j] = int8_t(abs(i / N - j / N) + abs(i % N - j % N));
        for (int j = 0; j < 13; ++j) {
            int lim = (j == 12) ? 16 : 256;
            for (int m = 1; m < lim; ++m) vsum[j][m] = vsum[j][m & (m - 1)] + V[8 * j + __builtin_ctz(m)];
        }
        vn.load(ts);
        pn.load(ts);
    }
} G;

inline int bb_vsum(BB x) {
    uint64_t lo = uint64_t(x), hi = uint64_t(x >> 64); int s = 0;
    for (int j = 0; j < 8; ++j) s += G.vsum[j][(lo >> (8 * j)) & 255];
    for (int j = 0; j < 5; ++j) s += G.vsum[j + 8][(hi >> (8 * j)) & 255];
    return s;
}
inline BB dilate(BB b) { return ((b & G.not_l) >> 1) | ((b & G.not_r) << 1) | (b >> N) | ((b << N) & G.all100); }
inline BB reach_bb(BB own, int p) {
    BB c = bit(p); if (!(own & c)) return c;
    for (;;) { BB n = c | (dilate(c) & own); if (n == c) break; c = n; }
    return c | dilate(c);
}
inline int max_v_cell(BB b) {
    int best = -1, bv = -1;
    while (b) { int i = pop_lsb(b); if (G.V[i] > bv) { bv = G.V[i]; best = i; } }
    return best;
}
inline BB max_v_mask(BB b, int& mv) {
    BB m = 0; mv = -1;
    while (b) {
        int i = pop_lsb(b), v = G.V[i];
        if (v > mv) { mv = v; m = bit(i); }
        else if (v == mv) m |= bit(i);
    }
    return m;
}
inline void top2_v(BB b, float& v1, float& v2) {
    int b1 = -1, b2 = -1;
    while (b) { int v = G.V[pop_lsb(b)]; if (v > b1) { b2 = b1; b1 = v; } else if (v > b2) b2 = v; }
    v1 = b1 >= 0 ? b1 * 0.001f : 0.0f; v2 = b2 >= 0 ? b2 * 0.001f : 0.0f;
}
inline int nth_bit(BB b, int k) {
    uint64_t lo = uint64_t(b); int clo = __builtin_popcountll(lo);
    uint64_t w = (k < clo) ? lo : uint64_t(b >> 64); int off = (k < clo) ? 0 : 64;
    if (k >= clo) k -= clo; while (k-- > 0) w &= w - 1;
    return off + __builtin_ctzll(w);
}

struct FastRng {
    uint64_t s;
    explicit FastRng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t u64() { uint64_t x = s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return s = x; }
    inline float f32() { return float(u64() >> 40) * (1.0f / 16777216.0f); }
};

struct BState {
    BB own[2], reach[2]; int sc[2]; int8_t pos[2];
    inline BB legal(int p) const { return reach[p] & ~bit(pos[1 - p]); }
    static BState from(const State& st) {
        BState s{};
        for (int r = 0; r < N; ++r) for (int c = 0; c < N; ++c) {
            int o = st.owner[r][c];
            if (o == 0 || o == 1) { int i = r * N + c; s.own[o] |= bit(i); s.sc[o] += G.V[i]; }
        }
        s.pos[0] = int8_t(st.pos[0].first * N + st.pos[0].second);
        s.pos[1] = int8_t(st.pos[1].first * N + st.pos[1].second);
        s.reach[0] = reach_bb(s.own[0], s.pos[0]);
        s.reach[1] = reach_bb(s.own[1], s.pos[1]);
        return s;
    }
    inline void step(int a0, int a1) {
        if (a0 == a1) {
            BB b = bit(a0);
            if (own[0] & b) pos[0] = int8_t(a0);
            else if (own[1] & b) pos[1] = int8_t(a1);
            return;
        }
        pos[0] = int8_t(a0); pos[1] = int8_t(a1);
        BB b0 = bit(a0), b1 = bit(a1);
        bool lost0 = false, lost1 = false, gain0 = false, gain1 = false;
        if (!(own[0] & b0)) { if (own[1] & b0) { own[1] &= ~b0; sc[1] -= G.V[a0]; lost1 = true; } own[0] |= b0; sc[0] += G.V[a0]; gain0 = true; }
        if (!(own[1] & b1)) { if (own[0] & b1) { own[0] &= ~b1; sc[0] -= G.V[a1]; lost0 = true; } own[1] |= b1; sc[1] += G.V[a1]; gain1 = true; }
        if (lost0) reach[0] = reach_bb(own[0], pos[0]);
        else if (gain0) { BB d0 = dilate(b0); if ((own[0] & ~reach[0]) & d0) reach[0] = reach_bb(own[0], pos[0]); else reach[0] |= d0; }
        if (lost1) reach[1] = reach_bb(own[1], pos[1]);
        else if (gain1) { BB d1 = dilate(b1); if ((own[1] & ~reach[1]) & d1) reach[1] = reach_bb(own[1], pos[1]); else reach[1] |= d1; }
    }
};

struct OppParam { float wa, wc, eps; };

inline BB opp_greedy_mask(const BState& s, const OppParam& par, BB l1) {
    int ve = -1, vs = -1;
    BB me = max_v_mask(l1 & ~(s.own[0] | s.own[1]), ve);
    BB ms = max_v_mask(l1 & s.own[0], vs);
    double se = me ? double(par.wa) * ve : -1.0, ss = ms ? double(par.wc) * vs : -1.0;
    double best = max(se, ss);
    if (best < 0.0) return l1;
    double tol = 1e-9 * max(best, 1.0);
    return (se >= best - tol ? me : BB(0)) | (ss >= best - tol ? ms : BB(0));
}
inline int opp_greedy(const BState& s, const OppParam& par, FastRng& rng, BB l1) {
    BB m = opp_greedy_mask(s, par, l1);
    int k = popcnt(m);
    return k == 1 ? pop_lsb(m) : nth_bit(m, int(rng.u64() % k));
}
inline int opp_act(const BState& s, const OppParam& par, FastRng& rng, int& pred1, bool& is_rand) {
    BB l1 = s.legal(1); pred1 = opp_greedy(s, par, rng, l1); is_rand = (rng.f32() < par.eps);
    return is_rand ? nth_bit(l1, int(rng.u64() % popcnt(l1))) : pred1;
}
inline float exact_ln(int s0, int s1) { return log1pf(float(s0) / float(max(1, s1))); }

inline float terminal_leaf(const BState& s, int a0, int a1) {
    int s0 = s.sc[0], s1 = s.sc[1];
    if (a0 != a1) {
        BB b0 = bit(a0), b1 = bit(a1);
        if (!(s.own[0] & b0)) { s0 += G.V[a0]; if (s.own[1] & b0) s1 -= G.V[a0]; }
        if (!(s.own[1] & b1)) { s1 += G.V[a1]; if (s.own[0] & b1) s0 -= G.V[a1]; }
    }
    return exact_ln(s0, s1);
}

pair<int, int> exact_last2(const PurePolicyValueModel& model, const State& st, const ParticleFilterSmc& pf) {
    G.init(st, model.u1m2_tensors);
    const BState bs = BState::from(st);
    BB l0 = bs.legal(0);
    if (popcnt(l0) <= 1) { int c = l0 ? pop_lsb(l0) : bs.pos[0]; return {c / N, c % N}; }
    const int rem = T - st.turn, np = int(pf.particles.size());
    struct SP { double r; float eps, w; };
    vector<SP> sp(np);
    for (int i = 0; i < np; ++i) {
        const auto& p = pf.particles[i];
        sp[i] = {p.wa / max(1e-9, p.wc), float(p.eps), float(pf.weights[i])};
    }
    sort(sp.begin(), sp.end(), [](const SP& a, const SP& b) { return a.r < b.r; });
    vector<double> rval(np);
    vector<float> pdet(np + 1);
    float tot_eps = 0.0f; pdet[0] = 0.0f;
    for (int i = 0; i < np; ++i) {
        rval[i] = sp[i].r; pdet[i + 1] = pdet[i] + sp[i].w * (1.0f - sp[i].eps); tot_eps += sp[i].w * sp[i].eps;
    }
    auto opp_probs = [&](const BState& s, const vector<float>& pd, float te,
                         BB& me, BB& ms, float& p_me, float& p_ms, float& p_uni, int& s_lo, int& s_hi) {
        BB l1 = s.legal(1); int n1 = popcnt(l1), ve = -1, vs = -1;
        me = max_v_mask(l1 & ~(s.own[0] | s.own[1]), ve);
        ms = max_v_mask(l1 & s.own[0], vs);
        int ke = popcnt(me), ks = popcnt(ms);
        p_me = p_ms = 0.0f; p_uni = te / float(n1);
        if (ke == 0 && ks == 0) {
            p_uni = 1.0f / float(n1); s_lo = 0; s_hi = np;
        } else if (ke > 0 && ks == 0) {
            s_lo = 0; s_hi = 0; p_me = pd[np] / float(ke);
        } else if (ke == 0 && ks > 0) {
            s_lo = np; s_hi = np; p_ms = pd[np] / float(ks);
        } else {
            double thr = double(vs) / double(ve);
            s_lo = int(lower_bound(rval.begin(), rval.end(), thr * (1.0 - 1e-9)) - rval.begin());
            s_hi = int(upper_bound(rval.begin(), rval.end(), thr * (1.0 + 1e-9)) - rval.begin());
            float p_tie = (pd[s_hi] - pd[s_lo]) / float(ke + ks);
            p_ms = pd[s_lo] / float(ks) + p_tie;
            p_me = (pd[np] - pd[s_hi]) / float(ke) + p_tie;
        }
    };
    BB l1 = bs.legal(1), me1 = 0, ms1 = 0;
    int n1 = popcnt(l1), s_lo1 = 0, s_hi1 = 0;
    float p_me1 = 0.0f, p_ms1 = 0.0f, p_uni1 = 0.0f;
    opp_probs(bs, pdet, tot_eps, me1, ms1, p_me1, p_ms1, p_uni1, s_lo1, s_hi1);
    if (rem <= 1) {
        int best = -1; double bv = -1e18; BB t0 = l0;
        while (t0) {
            int a0 = pop_lsb(t0); double ev = 0.0; BB t1 = l1;
            while (t1) {
                int a1 = pop_lsb(t1); BB ba = bit(a1);
                float pr = p_uni1 + ((me1 & ba) ? p_me1 : 0.0f) + ((ms1 & ba) ? p_ms1 : 0.0f);
                ev += double(pr) * double(terminal_leaf(bs, a0, a1));
            }
            if (ev > bv) { bv = ev; best = a0; }
        }
        return {best / N, best % N};
    }
    const int ke1 = popcnt(me1), ks1 = popcnt(ms1);
    const bool all_uni1 = (ke1 == 0 && ks1 == 0);
    const float inv_ke1 = ke1 > 0 ? 1.0f / float(ke1) : 0.0f;
    const float inv_ks1 = ks1 > 0 ? 1.0f / float(ks1) : 0.0f;
    const float inv_kt1 = (ke1 + ks1) > 0 ? 1.0f / float(ke1 + ks1) : 0.0f;
    struct OppBranch { int a1; float prob; vector<float> pdet; float te; };
    vector<OppBranch> brs; brs.reserve(n1);
    BB t1 = l1; float inv_n1 = 1.0f / float(n1);
    while (t1) {
        int a1 = pop_lsb(t1); BB ba = bit(a1);
        const bool in_e = (me1 & ba) != 0, in_s = (ms1 & ba) != 0;
        float pr = p_uni1 + (in_e ? p_me1 : 0.0f) + (in_s ? p_ms1 : 0.0f);
        if (pr <= 1e-6f) continue;
        OppBranch ob{a1, pr, vector<float>(np + 1, 0.0f), 0.0f};
        float wsum = 0.0f, te = 0.0f;
        for (int i = 0; i < np; ++i) {
            float lik = inv_n1;
            if (!all_uni1) {
                float det_p = (i < s_lo1) ? (in_s ? inv_ks1 : 0.0f)
                            : ((i < s_hi1) ? ((in_e || in_s) ? inv_kt1 : 0.0f)
                                           : (in_e ? inv_ke1 : 0.0f));
                lik = sp[i].eps * inv_n1 + (1.0f - sp[i].eps) * det_p;
            }
            float wn = sp[i].w * lik; wsum += wn;
            ob.pdet[i + 1] = ob.pdet[i] + wn * (1.0f - sp[i].eps); te += wn * sp[i].eps;
        }
        if (wsum > 0.0f) { float inv = 1.0f / wsum; for (int i = 1; i <= np; ++i) ob.pdet[i] *= inv; ob.te = te * inv; }
        else { ob.pdet = pdet; ob.te = tot_eps; }
        brs.push_back(move(ob));
    }
    int best = -1; double bv = -1e18; BB t0 = l0;
    while (t0) {
        int a0 = pop_lsb(t0); double ev = 0.0;
        for (const auto& ob : brs) {
            BState ch = bs; ch.step(a0, ob.a1);
            BB me2 = 0, ms2 = 0; float p_me2 = 0.0f, p_ms2 = 0.0f, p_uni2 = 0.0f; int s_lo2 = 0, s_hi2 = 0;
            opp_probs(ch, ob.pdet, ob.te, me2, ms2, p_me2, p_ms2, p_uni2, s_lo2, s_hi2);
            int op2[HW], no2 = 0; float op2_p[HW]; BB tl1 = ch.legal(1);
            while (tl1) {
                int x = pop_lsb(tl1); BB bx = bit(x);
                op2[no2] = x;
                op2_p[no2++] = p_uni2 + ((me2 & bx) ? p_me2 : 0.0f) + ((ms2 & bx) ? p_ms2 : 0.0f);
            }
            float best2 = -1e9f; BB tl0 = ch.legal(0);
            while (tl0) {
                int m2 = pop_lsb(tl0); float v2 = 0.0f;
                for (int j = 0; j < no2; ++j) v2 += op2_p[j] * terminal_leaf(ch, m2, op2[j]);
                if (v2 > best2) best2 = v2;
            }
            ev += double(ob.prob) * double(best2);
        }
        if (ev > bv) { bv = ev; best = a0; }
    }
    return {best / N, best % N};
}

inline void prepare_pol_table(const BState& s, const OppParam& mp, int left) {
    BB own0 = s.own[0], own1 = s.own[1], emp = G.all100 & ~(own0 | own1), r0 = s.reach[0];
    float gf[PG] = {
        left * 0.01f, 1.0f / (left + 6.0f), s.sc[0] * 0.001f, s.sc[1] * 0.001f,
        min(12.0f, float(s.sc[0]) / (float(s.sc[1]) + 1000.0f)),
        popcnt(own0) * 0.02f, popcnt(own1) * 0.1f, popcnt(emp) * 0.01f,
        mp.wa, mp.wc, mp.eps, mp.wc / (mp.wa + 0.01f), G.v_max * 0.001f, G.v_std * 0.001f,
        popcnt(s.legal(0) & own1) * 0.2f, popcnt(s.legal(1) & own0) * 0.1f
    };
    alignas(32) float bg[PH];
    for (int o = 0; o < PH; ++o) bg[o] = G.pn.bias[o];
    for (int i = 0; i < PG; ++i) { float x = gf[i]; for (int o = 0; o < PH; ++o) bg[o] += x * G.pn.wg[i][o]; }
    auto maxv = [&](BB b) -> float { int q = max_v_cell(b); return q >= 0 ? G.V[q] * 0.001f : 0.0f; };
    alignas(32) float bx[HW][PH];
    for (int i = 0; i < HW; ++i) {
        BB nb = G.adj[i], fresh = nb & ~r0;
        float cf[PC] = {
            G.V[i] * 0.001f, G.V[i] / max(1.0f, G.v_max), G.deg[i] * 0.25f, bb_vsum(nb) * 0.001f, maxv(nb),
            popcnt(nb & own0) * 0.25f, popcnt(nb & own1) * 0.25f, popcnt(nb & emp) * 0.25f,
            maxv(nb & emp), maxv(nb & own1), popcnt(fresh) * 0.25f, maxv(fresh),
            G.manh[i][s.pos[1]] * 0.1f, G.manh[i][s.pos[0]] * 0.1f,
            (own0 & bit(i)) ? 1.0f : 0.0f, (own1 & bit(i)) ? 1.0f : 0.0f
        };
        for (int o = 0; o < PH; ++o) bx[i][o] = bg[o];
        for (int j = 0; j < PC; ++j) { float x = cf[j]; for (int o = 0; o < PH; ++o) bx[i][o] += x * G.pn.wc[j][o]; }
    }
    for (int r = 0; r < PROWS; ++r)
        for (int i = 0; i < HW; ++i) G.pn.pts[r][i] = G.pn.dot_relu(bx[i], G.pn.ws[r]);
}

inline int pol_slot_row(const BState& s, int i, int pred1, bool has_steal) {
    BB bi = bit(i);
    int kind = (i == pred1) ? ((s.own[0] & bi) ? 3 : ((s.own[1] & bi) ? 4 : 2))
                            : ((s.own[1] & bi) ? 1 : ((s.own[0] & bi) ? 5 : 0));
    int phase = ((s.own[0] & bit(pred1)) ? 2 : 0) + (has_steal ? 1 : 0);
    int prox = (G.adj[s.pos[1]] & bi) ? 3 : ((G.adj[pred1] & bi) ? 2 : ((s.reach[1] & bi) ? 1 : 0));
    return kind * 16 + phase * 4 + prox;
}

inline int pol_table_play(const BState& s, int pred1) {
    BB l0 = s.legal(0), safe = l0 & ~bit(pred1), emp = ~(s.own[0] | s.own[1]);
    BB stl = safe & s.own[1], fr = safe & emp;
    bool has_steal = (stl != 0);
    BB opts = stl | (l0 & bit(pred1));
    int cf = max_v_cell(fr); if (cf >= 0) opts |= bit(cf);
    int cfn = max_v_cell(fr & s.reach[1]); if (cfn >= 0) opts |= bit(cfn);
    opts |= fr & G.adj[s.pos[1]];
    if (!has_steal && fr && !(fr & (s.reach[1] | G.adj[s.pos[1]]))) {
        int op = s.pos[1], bd = 99, bi = -1, bv = -1; BB tmp = fr;
        while (tmp) { int i = pop_lsb(tmp), d = G.manh[i][op]; if (d < bd || (d == bd && G.V[i] > bv)) { bd = d; bi = i; bv = G.V[i]; } }
        if (bi >= 0) opts |= bit(bi);
    }
    if (!opts) opts = l0;
    int best = -1; float bsc = -1e18f;
    while (opts) { int i = pop_lsb(opts); float q = G.pn.pts[pol_slot_row(s, i, pred1, has_steal)][i]; if (q > bsc) { bsc = q; best = i; } }
    return best;
}

inline float leaf_base(const BState& s, int rem) {
    if (rem <= 0) return exact_ln(s.sc[0], s.sc[1]);
    float y = min(1.0f, rem * 0.12f); int n1 = popcnt(s.own[1]), k = popcnt(s.legal(0) & s.own[1]);
    float a = float(s.sc[0]) + rem * 610.0f;
    float b = float(s.sc[1]) + (n1 * 1000.0f - float(s.sc[1])) * 0.55f * y + rem * 115.0f;
    b += y * 1.35f * (k == 0 ? 1400.0f : (k == 1 ? 450.0f : 0.0f));
    return log1pf(a / max(1.0f, b));
}

inline float leaf_eval_nn(const BState& s, const OppParam& par, int rem) {
    float base = leaf_base(s, rem);
    if (rem <= 0) return base;
    BB own0 = s.own[0], own1 = s.own[1], emp = G.all100 & ~(own0 | own1);
    BB r0 = s.reach[0], r1 = s.reach[1], l0 = s.legal(0), l1 = s.legal(1);
    BB hit0 = l0 & own1, hit1 = l1 & own0, e0 = l0 & emp, e1 = l1 & emp, shE = e0 & e1;
    int n0 = popcnt(own0), n1 = popcnt(own1), ne = popcnt(emp);
    auto maxv = [&](BB b) -> float { int c = max_v_cell(b); return c >= 0 ? G.V[c] * 0.001f : 0.0f; };
    float h0_1, h0_2, h1_1, h1_2, e0_1, e0_2, e1_1, e1_2;
    top2_v(hit0, h0_1, h0_2); top2_v(hit1, h1_1, h1_2); top2_v(e0, e0_1, e0_2); top2_v(e1, e1_1, e1_2);
    FastRng dummy(1); int pred1 = opp_greedy(s, par, dummy, l1);
    BB s2a = dilate(l0) & own1 & ~l0, s2f = dilate(l1) & emp & ~l1, a1 = G.adj[s.pos[1]];
    alignas(32) float f[NF] = {
        rem * 0.01f, 1.0f / (rem + 6.0f), base, s.sc[0] * 0.001f, s.sc[1] * 0.001f,
        1.0f / (s.sc[1] * 0.001f + 1.0f), min(12.0f, float(s.sc[0]) / (float(s.sc[1]) + 1000.0f)),
        G.manh[s.pos[0]][s.pos[1]] * 0.1f, par.eps, par.wa, par.wc, par.wc / (par.wa + 0.01f), par.wa - par.wc,
        ne * 0.01f, bb_vsum(emp) * 0.001f, maxv(emp), popcnt(shE) * 0.1f, maxv(shE), G.v_max * 0.001f, G.v_std * 0.001f,
        n0 * 0.02f, popcnt(l0) * 0.05f, popcnt(own0 & ~r0) * 0.1f, bb_vsum(own0 & ~r0) * 0.001f,
        popcnt(hit0) * 0.2f, popcnt(hit0 & r1) * 0.2f, h0_1, bb_vsum(hit0) * 0.001f, maxv(hit0 & ~r1),
        popcnt(e0) * 0.1f, e0_1, maxv(e0 & ~r1), G.V[s.pos[0]] * 0.001f, (dilate(bit(s.pos[0])) & own1) ? 1.0f : 0.0f,
        n1 * 0.1f, 1.0f / (n1 + 1.0f), popcnt(l1) * 0.1f, popcnt(own1 & ~r1) * 0.2f, bb_vsum(own1 & ~r1) * 0.001f,
        popcnt(hit1) * 0.1f, h1_1, bb_vsum(hit1) * 0.001f, popcnt(e1) * 0.1f, e1_1, bb_vsum(e1) * 0.001f,
        G.V[s.pos[1]] * 0.001f, (own0 & bit(pred1)) ? 1.0f : 0.0f, G.V[pred1] * 0.001f,
        h0_2, h1_2, e0_2, e1_2, popcnt(s2a) * 0.2f, bb_vsum(s2a) * 0.001f, popcnt(s2f) * 0.1f, bb_vsum(s2f) * 0.001f,
        popcnt(a1 & own0) * 0.25f, popcnt(a1 & own1) * 0.25f, popcnt(a1 & emp) * 0.25f, maxv(a1 & ~own1),
        float(s.sc[0]) / float(max(1, n0) * 1000), float(s.sc[1]) / float(max(1, n1) * 1000), G.v_q90 * 0.001f, G.v_q50 * 0.001f
    };
    return base + min(1.0f, rem * 0.25f) * G.vn.run(f);
}

inline float terminal_solve(const BState& s, const OppParam& par) {
    BB l1 = s.legal(1), gm = opp_greedy_mask(s, par, l1);
    int n1 = popcnt(l1), kg = popcnt(gm);
    BB l0 = s.legal(0), safe = l0 & ~gm, emp = ~(s.own[0] | s.own[1]);
    float ratio = float(s.sc[0]) / float(max(1, s.sc[1])), ur = par.eps / float(n1);
    float gp = (1.0f - par.eps) / float(kg);
    int best = -1, c; float bsc = -1e9f;
    auto consider = [&](int i, float q) { float sc = q * G.V[i]; if (sc > bsc) { bsc = sc; best = i; } };
    if ((c = max_v_cell(safe & s.own[1] & ~l1)) >= 0) consider(c, 1.0f + ratio);
    if ((c = max_v_cell(safe & s.own[1] & l1)) >= 0) consider(c, (1.0f + ratio) * (1.0f - ur));
    if ((c = max_v_cell(safe & s.own[0] & l1)) >= 0) consider(c, ur * (1.0f + ratio));
    if ((c = max_v_cell(safe & emp & ~l1)) >= 0) consider(c, 1.0f);
    if ((c = max_v_cell(safe & emp & l1)) >= 0) consider(c, 1.0f + ur * (ratio - 1.0f));
    if (l0 & gm) {
        float t = gp + ur;
        if ((c = max_v_cell(l0 & gm & s.own[0])) >= 0) consider(c, t * (1.0f + ratio));
        if ((c = max_v_cell(l0 & gm & s.own[1])) >= 0) consider(c, (1.0f - t) * (1.0f + ratio));
        if ((c = max_v_cell(l0 & gm & emp)) >= 0) consider(c, 1.0f + t * (ratio - 1.0f));
    }
    if (best < 0) best = pop_lsb(l0);
    float gsum = 0.0f; BB tg = gm;
    while (tg) gsum += terminal_leaf(s, best, pop_lsb(tg));
    float sum = 0.0f; BB t = l1;
    while (t) sum += terminal_leaf(s, best, pop_lsb(t));
    return gp * gsum + ur * sum;
}

struct Drift {
    float acc, eps, own, opp, blk_u, blk_t;
    inline void setup(const BState& s, float e, int left) {
        acc = 0.0f; eps = e;
        float late = clamp((18.0f - left) * (1.0f / 9.0f), 0.0f, 1.0f), mid = clamp((60.0f - left) * (1.0f / 30.0f), 0.0f, 1.0f);
        float mine = min(1.0f, (s.sc[1] + left * 180.0f + 1500.0f) / (s.sc[0] + left * 480.0f + 1500.0f));
        own = 0.001f * mine * (0.46f + 0.07f * mid + 0.15f * late);
        opp = 0.001f * (0.43f + 0.13f * mid + 0.27f * late);
        blk_u = 0.001f * mine * (0.52f - 0.23f * mid - 0.10f * late);
        blk_t = 0.001f * (0.56f + 0.15f * mid + 0.25f * late);
    }
    inline void add(const BState& s, int a0, int a1, int pred1, bool is_rand) {
        BB l1 = s.legal(1), ord = l1 & ~bit(a0), dmg = ord & s.own[0], scr = ord & ~s.own[1];
        float blk = ((l1 & bit(a0)) && !(s.own[0] & bit(a0))) ? G.V[a0] * (blk_u + ((s.own[1] & bit(a0)) ? blk_t : 0.0f)) : 0.0f;
        float mean = (bb_vsum(dmg) * own + bb_vsum(scr) * opp + blk) / float(popcnt(l1));
        auto cost = [&](int i) { if (i == a0) return blk; BB x = bit(i); return G.V[i] * ((x & dmg ? own : 0.0f) + (x & scr ? opp : 0.0f)); };
        float g = cost(pred1); acc += eps * (g - mean); if (is_rand) acc += cost(a1) - g;
    }
};

struct TNode {
    uint64_t key; float sum; int n;
    int8_t a[K_TREE]; float prior[K_TREE]; int cnt[K_TREE]; float tot[K_TREE];

    void make(const BState& s, int pred1, int def) {
        BB l0 = s.legal(0) & ~bit(def), cand = l0 & ~(s.own[0] & ~s.reach[1]);
        if (!cand) cand = l0;
        a[0] = -1; for (int j = 1; j < K_TREE; ++j) { a[j] = -1; prior[j] = -1e9f; }
        bool has_steal = ((l0 & s.own[1] & ~bit(pred1)) != 0);
        while (cand) {
            int i = pop_lsb(cand);
            float sc = G.pn.pts[pol_slot_row(s, i, pred1, has_steal)][i];
            if (sc <= prior[K_TREE - 1]) continue;
            int j = K_TREE - 1;
            while (j > 1 && sc > prior[j - 1]) { prior[j] = prior[j - 1]; a[j] = a[j - 1]; --j; }
            a[j] = int8_t(i); prior[j] = sc;
        }
        float mx = prior[1], totp = 0.0f; prior[0] = 0.22f;
        for (int j = 1; j < K_TREE; ++j) if (a[j] >= 0) { prior[j] = expf((prior[j] - mx) * 0.8f); totp += prior[j]; }
        if (totp > 0.0f) for (int j = 1; j < K_TREE; ++j) if (a[j] >= 0) prior[j] *= (1.0f - prior[0]) / totp;
        else prior[0] = 1.0f;
    }

    inline int choose(const BState& s, int pred1, int def, int dep, float scale) {
        if (n < TREE_THRESH || dep < 2) return 0;
        if (n == TREE_THRESH) make(s, pred1, def);
        float avg = sum / float(n), c = 0.95f * scale * sqrtf(float(n) * (dep * 0.29f + 0.2f));
        int best = 0; float mx = -1e9f; BB l0 = s.legal(0);
        for (int j = 0; j < K_TREE; ++j) {
            if (j && a[j] < 0) break;
            if (j && !(l0 & bit(a[j]))) continue;
            float q = (tot[j] - cnt[j] * avg + prior[j] * c) / (cnt[j] + 1.0f);
            if (q > mx) { mx = q; best = j; }
        }
        return best;
    }
};

struct TreePool {
    unsigned table[TREE_SLOTS]{}; TNode pool[TREE_CAP]; unsigned used = 0, gen = 0;
    inline void begin() { used = 0; gen += TREE_CAP; if (!gen) { memset(table, 0, sizeof(table)); gen = TREE_CAP; } }
    inline TNode& find(uint64_t key) {
        if (used == TREE_CAP) {
            TNode& nd = pool[TREE_CAP - 1]; nd.key = key; nd.sum = 0; nd.n = 0;
            memset(nd.cnt, 0, sizeof(nd.cnt)); memset(nd.tot, 0, sizeof(nd.tot)); return nd;
        }
        unsigned idx = unsigned(key >> 48);
        while ((table[idx] & ~(TREE_CAP - 1)) == gen) {
            unsigned id = table[idx] & (TREE_CAP - 1);
            if (pool[id].key == key) return pool[id];
            idx = (idx + 1) & (TREE_SLOTS - 1);
        }
        unsigned id = used++; table[idx] = gen | id;
        TNode& nd = pool[id]; nd.key = key; nd.sum = 0; nd.n = 0;
        memset(nd.cnt, 0, sizeof(nd.cnt)); memset(nd.tot, 0, sizeof(nd.tot)); return nd;
    }
} g_tree;

uint64_t g_epoch = 0;

inline float simulate_rollout(
    const BState& root, int a0_root, int a1_root, int pred1_root, bool rand_root,
    const OppParam& par, uint64_t seed, int d, int left
) {
    BState t = root;
    Drift dr; dr.setup(root, par.eps, left); dr.add(t, a0_root, a1_root, pred1_root, rand_root);
    t.step(a0_root, a1_root);
    FastRng rng(seed);
    TNode* path[TREE_DEPTH + 1]; uint64_t keys[TREE_DEPTH + 1]; int band[TREE_DEPTH + 1]; float past[TREE_DEPTH + 1];
    int plen = 0; uint64_t key = g_epoch * 18762341ULL; bool stop = false;
    float scale = 1000.0f / (float(root.sc[1]) + 115.0f * left + 1250.0f);
    bool end = (left == d && d > 1); int steps = d - (end ? 1 : 0);
    int prev_a0 = a0_root, prev_a1 = a1_root;
    for (int i = 1; i < steps; ++i) {
        key = (key ^ (uint64_t(prev_a0 * 127 + prev_a1) + 9182371ULL)) * 0x9e3779b97f4a7c15ULL;
        int pred1 = 0; bool is_rand = false;
        int a1 = opp_act(t, par, rng, pred1, is_rand);
        int a0 = pol_table_play(t, pred1);
        if (i <= TREE_DEPTH && !stop) {
            TNode& nd = g_tree.find(key);
            int j = nd.choose(t, pred1, a0, d - i, scale);
            keys[plen] = key; path[plen] = &nd; band[plen] = j; past[plen++] = dr.acc;
            if (j && (t.legal(0) & bit(nd.a[j]))) a0 = nd.a[j];
            if (nd.n < TREE_THRESH) stop = true;
        }
        dr.add(t, a0, a1, pred1, is_rand);
        t.step(a0, a1);
        prev_a0 = a0; prev_a1 = a1;
    }
    float val = end ? terminal_solve(t, par) : leaf_eval_nn(t, par, left - d);
    float res = val + scale * dr.acc;
    for (int i = 0; i < plen; ++i) {
        TNode* p = path[i]; if (p->key != keys[i]) continue;
        int j = band[i]; float local = val + scale * 0.90f * (dr.acc - past[i]);
        p->n++; p->sum += local; p->cnt[j]++; p->tot[j] += local;
    }
    return res;
}

inline double turn_share(int t) {
    if (t < 8) return 0.85 + t * 0.03;
    if (t >= 97) return 0.35;
    if (t >= 92) return 0.65;
    if (t >= 85) return 0.82;
    return t < 60 ? 1.05 : 1.0;
}

pair<int, int> search_u1m2(const PurePolicyValueModel& model, const State& st, const vector<ParticleFilterSmc>& pfilters) {
    G.init(st, model.u1m2_tensors);
    const BState bs = BState::from(st);
    const int left = T - st.turn;
    const int d = (left <= SEARCH_U1M2_END_FULL) ? left : min(left, SEARCH_U1M2_HORIZON);
    BB l0 = bs.legal(0), choices = l0 & ~(bs.own[0] & ~bs.reach[1]);
    if (!choices) choices = l0;

    const auto& pf = pfilters[0];
    const Particle mp = pf.mean();
    FastRng mrng(0x517cc1b727220a95ULL ^ (uint64_t(st.turn + 1) * 0x9e3779b97f4a7c15ULL));
    OppParam mean_par{float(mp.wa), float(mp.wc), float(mp.eps)};
    int mean_pred1 = opp_greedy(bs, mean_par, mrng, bs.legal(1));
    prepare_pol_table(bs, mean_par, left);

    struct Cand { int idx; double score; float logit; };
    vector<Cand> cands; cands.reserve(32);
    const bool hs = ((l0 & bs.own[1] & ~bit(mean_pred1)) != 0);
    BB tmp = choices;
    while (tmp) { int i = pop_lsb(tmp); cands.push_back({i, 0.0, G.pn.pts[pol_slot_row(bs, i, mean_pred1, hs)][i]}); }
    sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.logit > b.logit; });
    int n = int(cands.size());
    if (n <= 1) return n == 1 ? pair<int, int>{cands[0].idx / N, cands[0].idx % N} : st.pos[0];

    int keep = min(n, 16);
    while (keep > 6 && cands[0].logit - cands[keep - 1].logit > 5.5f) --keep;
    vector<Cand> kept(cands.begin(), cands.begin() + keep);
    for (int i = keep; i < n; ++i)
        if ((bs.own[1] & bit(cands[i].idx)) || cands[i].idx == mean_pred1) kept.push_back(cands[i]);
    n = int(kept.size());

    const int np = int(pf.particles.size());
    constexpr int POOL = 1024;
    OppParam pool[POOL];
    double step = 1.0 / POOL, u = mrng.f32() * step, acc = pf.weights[0]; int pi = 0;
    for (int i = 0; i < POOL; ++i) {
        double target = u + i * step;
        while (pi + 1 < np && acc < target) acc += pf.weights[++pi];
        const Particle& pp = pf.particles[pi];
        pool[i] = {float(pp.wa), float(pp.wc), float(pp.eps)};
    }
    for (int i = POOL - 1; i > 0; --i) swap(pool[i], pool[int(mrng.u64() % uint64_t(i + 1))]);

    const double strength = (1000.0 / (bs.sc[1] + left * 125.0 + 1850.0)) * SEARCH_U1M2_PRIOR_W * min(1.0, d * 0.16);
    for (auto& c : kept) c.score = double(c.logit) * strength;

    const double now_ms = chrono::duration<double, milli>(chrono::steady_clock::now() - g_start_time).count();
    double rem_shares = 0.0;
    for (int t = st.turn; t < T - 2; ++t) rem_shares += turn_share(t);
    double budget_ms = max(1.0, (SEARCH_U1M2_TARGET_MS - now_ms) * (turn_share(st.turn) / max(0.1, rem_shares)));
    budget_ms = min(budget_ms, max(0.5, 1910.0 - now_ms - 1.5 * max(0, T - 2 - st.turn)));
    const double deadline = now_ms + budget_ms;

    ++g_epoch;
    g_tree.begin();
    double wt[10], wsum = 0.0; int rounds = 0;
    for (int l = n; l > 1; l = (l + 1) / 2) { wt[rounds++] = pow(double(l), 0.32); wsum += wt[rounds - 1]; }
    double used_w = 0.0; int sims = 0, pcur = 0;
    for (int r = 0; r < rounds; ++r) {
        used_w += wt[r];
        const double until = now_ms + (deadline - now_ms) * (used_w / wsum);
        for (int k = 0; ; ++k) {
            const OppParam& par = pool[pcur]; pcur = (pcur + 1) & (POOL - 1);
            int pred1 = 0; bool is_rand = false;
            int a1 = opp_act(bs, par, mrng, pred1, is_rand);
            uint64_t seed = mrng.u64() ^ 0xbeef12345ULL;
            for (int i = 0; i < n; ++i)
                kept[i].score += double(simulate_rollout(bs, kept[i].idx, a1, pred1, is_rand, par, seed, d, left));
            sims += n;
            if ((sims * d >= 128 || k > 0) && (n * d >= 80 || (k & 3) == 0)) {
                if (chrono::duration<double, milli>(chrono::steady_clock::now() - g_start_time).count() >= until) break;
            }
        }
        sort(kept.begin(), kept.begin() + n, [](const Cand& a, const Cand& b) { return a.score > b.score; });
        n = (n + 1) / 2;
    }
    return {kept[0].idx / N, kept[0].idx % N};
}
}  // namespace u1m2
