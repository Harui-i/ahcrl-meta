// Game state, SMC particle filter, and observation encoder for AHC061.
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        state += 0x9e3779b97f4a7c15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double next_f64() { return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    double uniform(double lo, double hi) { return lo + (hi - lo) * next_f64(); }
    double normal() {
        double u1 = max(next_f64(), 1e-12);
        double u2 = next_f64();
        return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
    }
};

struct State {
    int m = 0, u = 0, turn = 0;
    array<array<int, N>, N> values{};
    array<array<int, N>, N> owner{};
    array<array<int, N>, N> level{};
    array<pair<int, int>, MAX_PLAYERS> pos{};
};

struct Particle {
    double wa = 0.0, wb = 0.0, wc = 0.0, wd = 0.0, eps = 0.0;
};

array<unsigned char, HW> connected_component_mask(const State& st, int player) {
    array<unsigned char, HW> vis{};
    auto [sx, sy] = st.pos[player];
    if (sx < 0 || sx >= N || sy < 0 || sy >= N) return vis;
    queue<pair<int, int>> q;
    vis[sx * N + sy] = 1;
    q.push({sx, sy});
    constexpr int dx[4] = {-1, 1, 0, 0}, dy[4] = {0, 0, -1, 1};
    while (!q.empty()) {
        auto [x, y] = q.front();
        q.pop();
        for (int d = 0; d < 4; ++d) {
            int nx = x + dx[d], ny = y + dy[d];
            if (0 <= nx && nx < N && 0 <= ny && ny < N) {
                int idx = nx * N + ny;
                if (!vis[idx] && st.owner[nx][ny] == player) {
                    vis[idx] = 1;
                    q.push({nx, ny});
                }
            }
        }
    }
    return vis;
}

array<unsigned char, HW> reach_mask(const State& st, int player) {
    auto comp = connected_component_mask(st, player);
    array<unsigned char, HW> reach = comp;
    constexpr int dx[4] = {-1, 1, 0, 0}, dy[4] = {0, 0, -1, 1};
    for (int x = 0; x < N; ++x) {
        for (int y = 0; y < N; ++y) {
            if (!comp[x * N + y]) continue;
            for (int d = 0; d < 4; ++d) {
                int nx = x + dx[d], ny = y + dy[d];
                if (0 <= nx && nx < N && 0 <= ny && ny < N) reach[nx * N + ny] = 1;
            }
        }
    }
    for (int p = 0; p < st.m; ++p) {
        if (p == player) continue;
        auto [px, py] = st.pos[p];
        if (0 <= px && px < N && 0 <= py && py < N) reach[px * N + py] = 0;
    }
    return reach;
}

vector<pair<int, int>> get_candidates(const State& st, int player) {
    auto reach = reach_mask(st, player);
    vector<pair<int, int>> out;
    out.reserve(32);
    for (int x = 0; x < N; ++x)
        for (int y = 0; y < N; ++y)
            if (reach[x * N + y]) out.push_back({x, y});
    return out;
}

struct CandSummary {
    int nc = 0;
    int max_val[4] = {-1, -1, -1, -1};
    int type_cnt[5] = {0, 0, 0, 0, 0};
    int cand_type[HW];
    int cand_val[HW];
};

CandSummary summarize_candidates(const State& st, int player, const vector<pair<int, int>>& cands) {
    CandSummary cs;
    cs.nc = static_cast<int>(cands.size());
    for (int i = 0; i < cs.nc; ++i) {
        auto [x, y] = cands[i];
        int o = st.owner[x][y], lv = st.level[x][y], val = st.values[x][y];
        int t = 4;
        if (o == -1) t = 0;
        else if (o == player) { if (lv < st.u) t = 1; }
        else if (lv == 1) t = 2;
        else t = 3;
        cs.cand_type[i] = t;
        cs.cand_val[i] = val;
        if (t < 4) {
            if (val > cs.max_val[t]) { cs.max_val[t] = val; cs.type_cnt[t] = 1; }
            else if (val == cs.max_val[t]) cs.type_cnt[t] += 1;
        } else {
            cs.type_cnt[4] += 1;
        }
    }
    return cs;
}

struct ParticleFilterSmc {
    vector<Particle> particles;
    vector<double> weights;
    SplitMix64 rng;
    mutable bool cache_valid = false;
    mutable int cache_mv[4]{}, cache_tc[5]{}, cache_max_p = -1;
    mutable double cache_eps = 0.0, cache_tb[5]{};

    ParticleFilterSmc(int n, uint64_t seed) : rng(seed) {
        n = max(n, 1);
        particles.reserve(n);
        for (int i = 0; i < n; ++i) {
            particles.push_back(Particle{
                rng.uniform(0.3, 1.0), rng.uniform(0.3, 1.0),
                rng.uniform(0.3, 1.0), rng.uniform(0.3, 1.0),
                rng.uniform(0.1, 0.5),
            });
        }
        weights.assign(n, 1.0 / static_cast<double>(n));
    }

    Particle mean() const {
        Particle m{0, 0, 0, 0, 0};
        for (size_t i = 0; i < particles.size(); ++i) {
            m.wa += weights[i] * particles[i].wa;
            m.wb += weights[i] * particles[i].wb;
            m.wc += weights[i] * particles[i].wc;
            m.wd += weights[i] * particles[i].wd;
            m.eps += weights[i] * particles[i].eps;
        }
        return m;
    }

    Particle stddev(const Particle& m) const {
        Particle v{0, 0, 0, 0, 0};
        for (size_t i = 0; i < particles.size(); ++i) {
            const double da = particles[i].wa - m.wa;
            const double db = particles[i].wb - m.wb;
            const double dc = particles[i].wc - m.wc;
            const double dd = particles[i].wd - m.wd;
            const double de = particles[i].eps - m.eps;
            v.wa += weights[i] * da * da;
            v.wb += weights[i] * db * db;
            v.wc += weights[i] * dc * dc;
            v.wd += weights[i] * dd * dd;
            v.eps += weights[i] * de * de;
        }
        return Particle{sqrt(max(v.wa, 0.0)), sqrt(max(v.wb, 0.0)), sqrt(max(v.wc, 0.0)),
                        sqrt(max(v.wd, 0.0)), sqrt(max(v.eps, 0.0))};
    }

    double ess() const {
        double s = 0.0;
        for (double w : weights) s += w * w;
        return s <= 0.0 ? 0.0 : 1.0 / s;
    }

    void update(const State& st, int player, pair<int, int> observed) {
        cache_valid = false;
        auto cands = get_candidates(st, player);
        auto it = find(cands.begin(), cands.end(), observed);
        if (it == cands.end() || cands.empty()) return;
        int obs_idx = static_cast<int>(it - cands.begin());
        CandSummary cs = summarize_candidates(st, player, cands);
        int obs_t = cs.cand_type[obs_idx];
        bool obs_can_win = (obs_t == 4) || (cs.cand_val[obs_idx] == cs.max_val[obs_t]);
        double inv_nc = 1.0 / static_cast<double>(cs.nc);
        double sum = 0.0;
        for (size_t i = 0; i < particles.size(); ++i) {
            const Particle& p = particles[i];
            double prob = p.eps * inv_nc;
            if (obs_can_win) {
                double s[4] = {
                    cs.max_val[0] > 0 ? cs.max_val[0] * p.wa : -1.0,
                    cs.max_val[1] > 0 ? cs.max_val[1] * p.wb : -1.0,
                    cs.max_val[2] > 0 ? cs.max_val[2] * p.wc : -1.0,
                    cs.max_val[3] > 0 ? cs.max_val[3] * p.wd : -1.0,
                };
                double best_s = max(max(s[0], s[1]), max(s[2], s[3]));
                if (best_s < 0.0) {
                    prob += (1.0 - p.eps) / static_cast<double>(max(cs.type_cnt[4], 1));
                } else if (obs_t < 4) {
                    double tol = 1e-9 * max(best_s, 1.0);
                    if (s[obs_t] >= best_s - tol) {
                        int best_cnt = 0;
                        for (int t = 0; t < 4; ++t) if (s[t] >= best_s - tol) best_cnt += cs.type_cnt[t];
                        prob += (1.0 - p.eps) / static_cast<double>(max(best_cnt, 1));
                    }
                }
            }
            double nw = weights[i] * max(prob, 1e-300);
            weights[i] = nw;
            sum += nw;
        }
        if (!isfinite(sum) || sum <= 0.0) {
            fill(weights.begin(), weights.end(), 1.0 / static_cast<double>(weights.size()));
            return;
        }
        for (double& w : weights) w /= sum;
        if (ess() < 0.5 * static_cast<double>(particles.size())) resample();
    }

    void resample() {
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
        for (int i = 0; i < n; ++i) {
            double target = u + i * step;
            while (idx + 1 < n && cum[idx] < target) ++idx;
            const Particle& p = particles[idx];
            auto jitter = [&](double val, double mu, double sd, double lo, double hi) {
                return min(max(a * val + (1.0 - a) * mu + h * sd * rng.normal(), lo), hi);
            };
            next_p.push_back(Particle{
                jitter(p.wa, m.wa, s.wa, 0.3, 1.0),
                jitter(p.wb, m.wb, s.wb, 0.3, 1.0),
                jitter(p.wc, m.wc, s.wc, 0.3, 1.0),
                jitter(p.wd, m.wd, s.wd, 0.3, 1.0),
                jitter(p.eps, m.eps, s.eps, 0.1, 0.5),
            });
        }
        particles = move(next_p);
        fill(weights.begin(), weights.end(), 1.0 / n);
    }

    array<float, HW> predictive_distribution(const State& st, int player, int max_p = 0) const {
        array<float, HW> dist{};
        auto cands = get_candidates(st, player);
        if (cands.empty()) return dist;
        CandSummary cs = summarize_candidates(st, player, cands);
        double base = 0.0;
        double type_bonus[5] = {0, 0, 0, 0, 0};
        if (cache_valid && cache_max_p == max_p
            && memcmp(cache_mv, cs.max_val, sizeof(cache_mv)) == 0
            && memcmp(cache_tc, cs.type_cnt, sizeof(cache_tc)) == 0) {
            base = cache_eps / static_cast<double>(cs.nc);
            memcpy(type_bonus, cache_tb, sizeof(type_bonus));
        } else {
            int n_total = static_cast<int>(particles.size());
            int stride = (max_p > 0 && max_p < n_total) ? max(1, n_total / max_p) : 1;
            double w_used = 0.0, eps_w_sum = 0.0;
            for (int i = 0; i < n_total; i += stride) {
                const Particle& p = particles[i];
                double w = weights[i];
                w_used += w;
                eps_w_sum += w * p.eps;
                double s[4] = {
                    cs.max_val[0] > 0 ? cs.max_val[0] * p.wa : -1.0,
                    cs.max_val[1] > 0 ? cs.max_val[1] * p.wb : -1.0,
                    cs.max_val[2] > 0 ? cs.max_val[2] * p.wc : -1.0,
                    cs.max_val[3] > 0 ? cs.max_val[3] * p.wd : -1.0,
                };
                double best_s = max(max(s[0], s[1]), max(s[2], s[3]));
                if (best_s < 0.0) {
                    type_bonus[4] += w * (1.0 - p.eps) / static_cast<double>(max(cs.type_cnt[4], 1));
                } else {
                    double tol = 1e-9 * max(best_s, 1.0);
                    int best_cnt = 0;
                    for (int t = 0; t < 4; ++t) if (s[t] >= best_s - tol) best_cnt += cs.type_cnt[t];
                    double bonus = w * (1.0 - p.eps) / static_cast<double>(max(best_cnt, 1));
                    for (int t = 0; t < 4; ++t) if (s[t] >= best_s - tol) type_bonus[t] += bonus;
                }
            }
            double inv_w = w_used > 0.0 ? (1.0 / w_used) : 1.0;
            double eps_m = eps_w_sum * inv_w;
            base = eps_m / static_cast<double>(cs.nc);
            for (int t = 0; t < 5; ++t) { type_bonus[t] *= inv_w; cache_tb[t] = type_bonus[t]; }
            cache_valid = true;
            cache_max_p = max_p;
            memcpy(cache_mv, cs.max_val, sizeof(cache_mv));
            memcpy(cache_tc, cs.type_cnt, sizeof(cache_tc));
            cache_eps = eps_m;
        }
        for (int i = 0; i < cs.nc; ++i) {
            int t = cs.cand_type[i];
            double p = base;
            if (t == 4) p += type_bonus[4];
            else if (cs.cand_val[i] == cs.max_val[t]) p += type_bonus[t];
            dist[cands[i].first * N + cands[i].second] = static_cast<float>(p);
        }
        return dist;
    }
};

array<float, MAX_PLAYERS> player_scores(const State& st) {
    array<float, MAX_PLAYERS> scores{};
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            if (st.owner[i][j] >= 0) scores[st.owner[i][j]] += static_cast<float>(st.values[i][j] * st.level[i][j]);
    return scores;
}

array<int, MAX_PLAYERS> player_id_map(const array<float, MAX_PLAYERS>& scores, int m) {
    array<int, MAX_PLAYERS> mapped;
    mapped.fill(-1);
    mapped[0] = 0;
    vector<int> enemies;
    for (int p = 1; p < m; ++p) enemies.push_back(p);
    sort(enemies.begin(), enemies.end(), [&](int a, int b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    });
    for (size_t rank = 0; rank < enemies.size(); ++rank) mapped[enemies[rank]] = static_cast<int>(rank + 1);
    return mapped;
}

array<float, HW> dist_to_sources(const array<unsigned char, HW>& sources) {
    constexpr int INF = 1000;
    array<int, HW> dist;
    dist.fill(INF);
    bool has_src = false;
    for (int i = 0; i < HW; ++i) if (sources[i]) { dist[i] = 0; has_src = true; }
    array<float, HW> out;
    if (!has_src) { out.fill(1.0f); return out; }
    for (int x = 0; x < N; ++x)
        for (int y = 0; y < N; ++y) {
            int idx = x * N + y;
            if (x > 0) dist[idx] = min(dist[idx], dist[(x - 1) * N + y] + 1);
            if (y > 0) dist[idx] = min(dist[idx], dist[x * N + y - 1] + 1);
        }
    for (int x = N - 1; x >= 0; --x)
        for (int y = N - 1; y >= 0; --y) {
            int idx = x * N + y;
            if (x + 1 < N) dist[idx] = min(dist[idx], dist[(x + 1) * N + y] + 1);
            if (y + 1 < N) dist[idx] = min(dist[idx], dist[x * N + y + 1] + 1);
        }
    for (int i = 0; i < HW; ++i) out[i] = dist[i] >= INF ? 1.0f : dist[i] / 18.0f;
    return out;
}

pair<vector<float>, vector<float>> encode(
    const State& st,
    const vector<pair<int, int>>& candidates,
    const vector<ParticleFilterSmc>& pfilters,
    int pf_max_particles = 0,
    bool need_af = true
) {
    vector<float> planes(NUM_PLANES * HW, 0.0f);
    auto at = [&](int pl, int x, int y) -> float& { return planes[(pl * N + x) * N + y]; };
    float mean_values = 0.0f;
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) mean_values += st.values[i][j];
    mean_values = max(mean_values / static_cast<float>(HW), 1.0f);
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) at(0, i, j) = st.values[i][j] / mean_values;

    auto scores = player_scores(st);
    auto mapped = player_id_map(scores, st.m);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            int o = st.owner[i][j];
            int mo = o < 0 ? -1 : mapped[o];
            at(mo + 2, i, j) = 1.0f;
            int lv = st.level[i][j];
            if (1 <= lv && lv <= MAX_LEVEL) at(9 + lv, i, j) = 1.0f;
        }
    }
    for (int p = 0; p < st.m; ++p) {
        int mp = mapped[p];
        auto [x, y] = st.pos[p];
        if (0 <= mp && mp < MAX_PLAYERS && 0 <= x && x < N && 0 <= y && y < N) at(15 + mp, x, y) = 1.0f;
    }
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
    for (int p = 0; p < st.m; ++p) {
        int mp = mapped[p];
        if (0 <= mp && mp < MAX_PLAYERS) {
            fill_n(&planes[(PLANE_PLAYER_SCORE_START + mp) * HW], HW, scores[p] / total_capacity);
            int pstart = PLANE_ORACLE_PARAM_START + mp * ORACLE_PARAMS_PER_PLAYER;
            Particle par = p > 0 ? pfilters[p - 1].mean() : Particle{};
            float vals[5] = {static_cast<float>(par.wa), static_cast<float>(par.wb),
                             static_cast<float>(par.wc), static_cast<float>(par.wd),
                             static_cast<float>(par.eps)};
            for (int k = 0; k < 5; ++k) fill_n(&planes[(pstart + k) * HW], HW, vals[k]);
        }
    }

    vector<array<unsigned char, HW>> comp_masks, reach_masks;
    vector<array<float, HW>> next_planes;
    comp_masks.reserve(st.m); reach_masks.reserve(st.m); next_planes.reserve(st.m);
    for (int p = 0; p < st.m; ++p) {
        comp_masks.push_back(connected_component_mask(st, p));
        reach_masks.push_back(reach_mask(st, p));
        if (p == 0) {
            array<float, HW> own_next{};
            for (int idx = 0; idx < HW; ++idx) own_next[idx] = reach_masks.back()[idx] ? 1.0f : 0.0f;
            next_planes.push_back(own_next);
        } else {
            next_planes.push_back(pfilters[p - 1].predictive_distribution(st, p, pf_max_particles));
        }
    }
    for (int p = 0; p < st.m; ++p) {
        int mp = mapped[p];
        if (mp < 0 || mp >= MAX_PLAYERS) continue;
        array<unsigned char, HW> owner_src{};
        for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) owner_src[i * N + j] = st.owner[i][j] == p;
        auto d_own = dist_to_sources(owner_src);
        auto d_cmp = dist_to_sources(comp_masks[p]);
        for (int idx = 0; idx < HW; ++idx) {
            planes[(PLANE_COMP_START + mp) * HW + idx] = comp_masks[p][idx] ? 1.0f : 0.0f;
            planes[(PLANE_REACH_START + mp) * HW + idx] = reach_masks[p][idx] ? 1.0f : 0.0f;
            planes[(PLANE_NEXT_GREEDY_START + mp) * HW + idx] = next_planes[p][idx];
            planes[(PLANE_DIST_OWNER_START + mp) * HW + idx] = d_own[idx];
            planes[(PLANE_DIST_COMP_START + mp) * HW + idx] = d_cmp[idx];
        }
    }

    const float inv_span = 1.0f / static_cast<float>(N - 1);
    const float p0x = static_cast<float>(st.pos[0].first) * inv_span;
    const float p0y = static_cast<float>(st.pos[0].second) * inv_span;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            at(PLANE_DIST_CENTER, i, j) = (fabsf(i - 4.5f) + fabsf(j - 4.5f)) / 9.0f;
            at(PLANE_X_NORM, i, j) = static_cast<float>(i) * inv_span;
            at(PLANE_Y_NORM, i, j) = static_cast<float>(j) * inv_span;
        }
    }
    fill_n(&planes[PLANE_POS0_X_NORM * HW], HW, p0x);
    fill_n(&planes[PLANE_POS0_Y_NORM * HW], HW, p0y);

    const float level_cap = max(static_cast<float>(HW * max(st.u, 1)), 1.0f);
    for (int p = 0; p < st.m; ++p) {
        int mp = mapped[p];
        if (mp < 0 || mp >= MAX_PLAYERS) continue;
        float ols = 0.0f, olvs = 0.0f, cls = 0.0f, clvs = 0.0f;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                float lv = static_cast<float>(st.level[i][j]);
                float lv_v = lv * static_cast<float>(st.values[i][j]);
                if (st.owner[i][j] == p) { ols += lv; olvs += lv_v; }
                if (comp_masks[p][i * N + j]) { cls += lv; clvs += lv_v; }
            }
        }
        int astart = PLANE_PLAYER_AGG_START + mp * PLAYER_AGG_FEATURES;
        fill_n(&planes[(astart + PLAYER_AGG_OWNER_LEVEL_SUM) * HW], HW, ols / level_cap);
        fill_n(&planes[(astart + PLAYER_AGG_OWNER_LEVEL_VALUE_SUM) * HW], HW, olvs / total_capacity);
        fill_n(&planes[(astart + PLAYER_AGG_COMP_LEVEL_SUM) * HW], HW, cls / level_cap);
        fill_n(&planes[(astart + PLAYER_AGG_COMP_LEVEL_VALUE_SUM) * HW], HW, clvs / total_capacity);
    }

    if (!need_af) return {move(planes), {}};

    vector<float> af(ACTION_FEATURE_DIM * HW, 0.0f);
    int top1_p = 0;
    float second_ai = 0.0f;
    for (int p = 1; p < st.m; ++p) {
        if (mapped[p] == 1) top1_p = p;
        else if (mapped[p] == 2) second_ai = scores[p];
    }
    const float cur_off = log2f(1.0f + player0_score / max(max_ai_score, 1.0f));
    const float inv_u = 1.0f / static_cast<float>(max(st.u, 1));
    const float inv_4mean = 1.0f / (4.0f * mean_values);
    const auto [pos0_x, pos0_y] = st.pos[0];
    constexpr int dx[4] = {-1, 1, 0, 0}, dy[4] = {0, 0, -1, 1};
    for (auto [x, y] : candidates) {
        int idx = x * N + y, o = st.owner[x][y], lv = st.level[x][y];
        float val = static_cast<float>(st.values[x][y]);
        float ds0 = 0.0f, dse = 0.0f, f_exp = 0.0f, f_upg = 0.0f, f_wst = 0.0f, f_cap = 0.0f, f_bnc = 0.0f;
        int nlv = lv;
        if (o == -1) { ds0 = val; f_exp = 1.0f; nlv = 1; }
        else if (o == 0) { if (lv < st.u) { ds0 = val; f_upg = 1.0f; nlv = lv + 1; } else f_wst = 1.0f; }
        else if (lv == 1) { ds0 = val; dse = val; f_cap = 1.0f; nlv = 1; }
        else { dse = val; f_bnc = 1.0f; nlv = lv - 1; }
        bool is_t1 = top1_p > 0 && o == top1_p;
        float dt1 = is_t1 ? dse : 0.0f;
        float nmax = is_t1 ? max(max_ai_score - dt1, second_ai) : max_ai_score;
        float doff = log2f(1.0f + (player0_score + ds0) / max(nmax, 1.0f)) - cur_off;
        float p_none = 1.0f;
        for (int p = 1; p < st.m; ++p) p_none *= (1.0f - min(max(next_planes[p][idx], 0.0f), 1.0f));
        float p_any = 1.0f - p_none;
        float p_top1 = top1_p > 0 ? next_planes[top1_p][idx] : 0.0f;
        float adj_uv = 0.0f, adj_oc = 0.0f;
        for (int d = 0; d < 4; ++d) {
            int nx = x + dx[d], ny = y + dy[d];
            if (0 <= nx && nx < N && 0 <= ny && ny < N) {
                if (st.owner[nx][ny] == 0) adj_oc += 1.0f;
                else adj_uv += static_cast<float>(st.values[nx][ny]);
            }
        }
        float feats[ACTION_FEATURE_DIM] = {
            doff, ds0 / total_capacity, dt1 / total_capacity, dse / total_capacity,
            f_exp, f_upg, f_wst, f_cap, f_bnc, static_cast<float>(nlv) * inv_u,
            p_any, p_top1, o != 0 ? p_any : 0.0f, o == 0 ? p_any : 0.0f,
            static_cast<float>(abs(x - pos0_x) + abs(y - pos0_y)) / 18.0f,
            adj_uv * inv_4mean, adj_oc * 0.25f,
        };
        for (int f = 0; f < ACTION_FEATURE_DIM; ++f) af[f * HW + idx] = feats[f];
    }
    return {move(planes), move(af)};
}

array<float, MAX_PLAYERS * 5> build_critic_features(const State& st, const vector<ParticleFilterSmc>& pfilters) {
    array<float, MAX_PLAYERS * 5> cf{};
    auto scores = player_scores(st);
    auto mapped = player_id_map(scores, st.m);
    for (int p = 1; p < st.m; ++p) {
        int mp = mapped[p];
        if (mp < 0 || mp >= MAX_PLAYERS) continue;
        Particle m = pfilters[p - 1].mean();
        cf[mp * 5 + 0] = static_cast<float>(m.wa);
        cf[mp * 5 + 1] = static_cast<float>(m.wb);
        cf[mp * 5 + 2] = static_cast<float>(m.wc);
        cf[mp * 5 + 3] = static_cast<float>(m.wd);
        cf[mp * 5 + 4] = static_cast<float>(m.eps);
    }
    return cf;
}

double official_score_f64(const State& st) {
    auto sc = player_scores(st);
    double s0 = sc[0], max_ai = 0.0;
    for (int p = 1; p < st.m; ++p) max_ai = max(max_ai, static_cast<double>(sc[p]));
    return 1e5 * log2(1.0 + s0 / max(max_ai, 1.0));
}

State simulate_step(const State& st, const vector<pair<int, int>>& moves) {
    State ns = st;
    ns.turn += 1;
    array<int, HW> mc{};
    for (int p = 0; p < st.m; ++p) mc[moves[p].first * N + moves[p].second] += 1;
    array<bool, MAX_PLAYERS> collected{};
    for (int p = 0; p < st.m; ++p) {
        auto [x, y] = moves[p];
        if (mc[x * N + y] >= 2 && ns.owner[x][y] != p) collected[p] = true;
    }
    for (int p = 0; p < st.m; ++p) {
        if (collected[p]) continue;
        auto [x, y] = moves[p];
        int o = ns.owner[x][y];
        if (o == -1) { ns.owner[x][y] = p; ns.level[x][y] = 1; }
        else if (o == p) { if (ns.level[x][y] < ns.u) ns.level[x][y] += 1; }
        else {
            ns.level[x][y] -= 1;
            if (ns.level[x][y] == 0) { ns.owner[x][y] = p; ns.level[x][y] = 1; }
            else collected[p] = true;
        }
    }
    for (int p = 0; p < st.m; ++p) if (!collected[p]) ns.pos[p] = moves[p];
    return ns;
}
