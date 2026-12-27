using PF = ParticleFilterSmc;
using PII = pair<int, int>;
struct SearchStats {
    int policy = 0;
    int one_ply = 0;
    int value = 0;
    int time_skip = 0;
    double nn_ms = 0.0;
    double t0_ms = -1.0;
} g_stats;

inline double elapsed_ms() {
    return chrono::duration<double, milli>(chrono::steady_clock::now() - g_start_time).count();
}

inline pair<int, int> d4_coord(int x, int y, int sym) {
    if (sym & 4) swap(x, y);
    if (sym & 1) x = N - 1 - x;
    if (sym & 2) y = N - 1 - y;
    return {x, y};
}

inline const int* d4_syms(int folds) {
    static constexpr int kSyms2[2] = {0, 3};
    static constexpr int kSyms4[4] = {0, 3, 5, 6};
    static constexpr int kSyms8[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    return folds == 2 ? kSyms2 : (folds == 4 ? kSyms4 : kSyms8);
}

vector<float> apply_d4_spatial(const vector<float>& src, int channels, int sym) {
    if (sym == 0) return src;
    vector<float> dst(src.size());
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) {
            auto [nr, nc] = d4_coord(r, c, sym);
            const int sidx = r * N + c, didx = nr * N + nc;
            for (int ch = 0; ch < channels; ++ch) dst[ch * HW + didx] = src[ch * HW + sidx];
        }
    }
    return dst;
}

vector<float> apply_d4_planes(const vector<float>& src, int sym, pair<int, int> pos0) {
    if (sym == 0) return src;
    vector<float> dst = apply_d4_spatial(src, NUM_PLANES, sym);
    auto [nx, ny] = d4_coord(pos0.first, pos0.second, sym);
    memcpy(&dst[PLANE_X_NORM * HW], &src[PLANE_X_NORM * HW], sizeof(float) * HW);
    memcpy(&dst[PLANE_Y_NORM * HW], &src[PLANE_Y_NORM * HW], sizeof(float) * HW);
    fill_n(&dst[PLANE_POS0_X_NORM * HW], HW, static_cast<float>(nx) / 9.0f);
    fill_n(&dst[PLANE_POS0_Y_NORM * HW], HW, static_cast<float>(ny) / 9.0f);
    return dst;
}

vector<float> forward_policy_tta(
    const PurePolicyValueModel& model, vector<float>& planes, const vector<float>& af,
    const vector<pair<int, int>>& candidates, pair<int, int> pos0
) {
    if constexpr (SEARCH_POLICY_TTA <= 1) {
        ++g_stats.policy;
        const double t0 = elapsed_ms();
        auto r = model.forward_policy(planes, af);
        g_stats.nn_ms += elapsed_ms() - t0;
        return r;
    } else {
        const double t0 = elapsed_ms();
        const int* syms = d4_syms(SEARCH_POLICY_TTA);
        vector<float> acc(HW, -INFINITY);
        for (auto [r, c] : candidates) acc[r * N + c] = 0.0f;
        for (int i = 0; i < SEARCH_POLICY_TTA; ++i) {
            auto p = apply_d4_planes(planes, syms[i], pos0);
            auto a = apply_d4_spatial(af, ACTION_FEATURE_DIM, syms[i]);
            auto out = model.forward_policy(p, a);
            ++g_stats.policy;
            for (auto [r, c] : candidates) {
                auto [nr, nc] = d4_coord(r, c, syms[i]);
                acc[r * N + c] += out[nr * N + nc];
            }
        }
        g_stats.nn_ms += elapsed_ms() - t0;
        const float inv = 1.0f / static_cast<float>(SEARCH_POLICY_TTA);
        for (auto [r, c] : candidates) acc[r * N + c] *= inv;
        return acc;
    }
}

float forward_value_orient(
    const PurePolicyValueModel& model, vector<float>& planes,
    const array<float, MAX_PLAYERS * 5>& cf, pair<int, int> pos0, bool rot
) {
    ++g_stats.value;
    const double t0 = elapsed_ms();
    float v;
    if (!rot) {
        v = model.forward_value(planes, cf);
    } else {
        vector<float> r = planes;
        for (int c = 0; c < NUM_PLANES; ++c) reverse(r.begin() + c * HW, r.begin() + (c + 1) * HW);
        memcpy(&r[PLANE_X_NORM * HW], &planes[PLANE_X_NORM * HW], sizeof(float) * HW);
        memcpy(&r[PLANE_Y_NORM * HW], &planes[PLANE_Y_NORM * HW], sizeof(float) * HW);
        fill_n(&r[PLANE_POS0_X_NORM * HW], HW, static_cast<float>(N - 1 - pos0.first) / 9.0f);
        fill_n(&r[PLANE_POS0_Y_NORM * HW], HW, static_cast<float>(N - 1 - pos0.second) / 9.0f);
        v = model.forward_value(r, cf);
    }
    g_stats.nn_ms += elapsed_ms() - t0;
    return v;
}

float forward_value_tta(
    const PurePolicyValueModel& model, vector<float>& planes,
    const array<float, MAX_PLAYERS * 5>& cf, pair<int, int> pos0
) {
    if constexpr (SEARCH_VALUE_TTA <= 1) {
        return forward_value_orient(model, planes, cf, pos0, false);
    } else if constexpr (SEARCH_VALUE_TTA == 2) {
        const float v1 = forward_value_orient(model, planes, cf, pos0, true);
        const float v0 = forward_value_orient(model, planes, cf, pos0, false);
        return 0.5f * (v0 + v1);
    } else {
        const double t0 = elapsed_ms();
        const int* syms = d4_syms(SEARCH_VALUE_TTA);
        float sum = 0.0f;
        for (int i = 0; i < SEARCH_VALUE_TTA; ++i) {
            auto p = apply_d4_planes(planes, syms[i], pos0);
            sum += model.forward_value(p, cf);
            ++g_stats.value;
        }
        g_stats.nn_ms += elapsed_ms() - t0;
        return sum / static_cast<float>(SEARCH_VALUE_TTA);
    }
}

vector<ParticleFilterSmc> compact_filters(const vector<ParticleFilterSmc>& src, int max_p) {
    if (max_p <= 0) return src;
    vector<ParticleFilterSmc> dst;
    dst.reserve(src.size());
    for (const auto& pf : src) {
        const int n = static_cast<int>(pf.particles.size());
        if (n <= max_p) {
            dst.push_back(pf);
            continue;
        }
        ParticleFilterSmc c(1, 1);
        c.particles.clear();
        c.weights.clear();
        c.rng = pf.rng;
        c.particles.reserve(max_p);
        c.weights.reserve(max_p);
        const int stride = max(1, n / max_p);
        double wsum = 0.0;
        for (int i = 0; i < n && static_cast<int>(c.particles.size()) < max_p; i += stride) {
            c.particles.push_back(pf.particles[i]);
            c.weights.push_back(pf.weights[i]);
            wsum += pf.weights[i];
        }
        if (wsum > 0.0) {
            for (double& w : c.weights) w /= wsum;
        }
        dst.push_back(move(c));
    }
    return dst;
}

vector<PII> predict_opponent_moves(
    const State& st, const vector<PF>& pfilters, vector<PF>* next_filters
) {
    vector<PII> moves(st.m);
    if (next_filters) *next_filters = compact_filters(pfilters, SEARCH_CHILD_PF_PARTICLES);
    for (int p = 1; p < st.m; ++p) {
        const auto distribution = pfilters[p - 1].predictive_distribution(st, p);
        const auto best = max_element(distribution.rbegin(), distribution.rend());
        const int index = static_cast<int>(distribution.rend() - best) - 1;
        moves[p] = {index / N, index % N};
        if (next_filters && st.turn + 1 < T) (*next_filters)[p - 1].update(st, p, moves[p]);
    }
    return moves;
}

PII endgame_beam_search(
    const PurePolicyValueModel& model, const State& st, const vector<PF>& pfilters,
    const vector<PII>& root_candidates, int root_count, const vector<float>& root_logits
) {
    struct BeamNode {
        State st;
        vector<PF> filters;
        int root_idx;
        double logit_sum;
        double score;
    };
    const double eg_t0 = elapsed_ms();
    const double hard_lim = SEARCH_TIME_LIMIT_MS - 25.0;
    const int eg_rem = max(2, T - st.turn);
    const double turn_lim = min(hard_lim, eg_t0 + max(8.0, (hard_lim - eg_t0) * (2.0 / static_cast<double>(eg_rem))));
    const double reward_scale = 100000.0 * SEARCH_REWARD_STD_TABLE[(st.u - 1) * 7 + (st.m - 2)];
    vector<PF> child_filters;
    auto root_moves = predict_opponent_moves(st, pfilters, &child_filters);
    vector<BeamNode> beam;
    beam.reserve(root_count);
    for (int i = 0; i < root_count; ++i) {
        root_moves[0] = root_candidates[i];
        State child = simulate_step(st, root_moves);
        const double rlogit = root_logits[root_candidates[i].first * N + root_candidates[i].second];
        double sc = round(official_score_f64(child)) / reward_scale + SEARCH_ENDGAME_PW * rlogit;
        if constexpr (SEARCH_ENDGAME_VALUE_PRUNE) {
            if (child.turn < T) {
                auto [cp, unused] = encode(child, get_candidates(child, 0), child_filters, 0, false);
                sc += SEARCH_GAMMA * forward_value_orient(
                    model, cp, build_critic_features(child, child_filters), child.pos[0], false);
            }
        }
        beam.push_back({move(child), child_filters, i, 0.0, sc});
    }
    while (!beam.empty() && beam.front().st.turn < T) {
        if (elapsed_ms() >= turn_lim) break;
        vector<BeamNode> next_beam;
        bool cut = false;
        for (const auto& node : beam) {
            if (elapsed_ms() >= turn_lim) { cut = true; break; }
            auto cands = get_candidates(node.st, 0);
            if (cands.empty()) cands.push_back(node.st.pos[0]);
            int k = min(SEARCH_ENDGAME_K, static_cast<int>(cands.size()));
            vector<float> l;
            if (static_cast<int>(cands.size()) > k || SEARCH_ENDGAME_STEP_PW > 0.0) {
                auto [p, a] = encode(node.st, cands, node.filters);
                l = forward_policy_tta(model, p, a, cands, node.st.pos[0]);
                partial_sort(cands.begin(), cands.begin() + k, cands.end(),
                             [&](auto u, auto v) { return l[u.first * N + u.second] > l[v.first * N + v.second]; });
            }
            vector<PF> nf;
            const bool need_filter = (node.st.turn + 1 < T);
            auto mv = predict_opponent_moves(node.st, node.filters, need_filter ? &nf : nullptr);
            const double root_bonus = SEARCH_ENDGAME_PW
                * root_logits[root_candidates[node.root_idx].first * N + root_candidates[node.root_idx].second];
            for (int j = 0; j < k; ++j) {
                mv[0] = cands[j];
                State nxt = simulate_step(node.st, mv);
                const double lsum = node.logit_sum + (l.empty() ? 0.0 : static_cast<double>(l[mv[0].first * N + mv[0].second]));
                double sc = round(official_score_f64(nxt)) / reward_scale + root_bonus + SEARCH_ENDGAME_STEP_PW * lsum;
                if constexpr (SEARCH_ENDGAME_VALUE_PRUNE) {
                    if (nxt.turn < T) {
                        auto [np, unused] = encode(nxt, get_candidates(nxt, 0), nf, 0, false);
                        sc += SEARCH_GAMMA * forward_value_orient(
                            model, np, build_critic_features(nxt, nf), nxt.pos[0], false);
                    }
                }
                next_beam.push_back({move(nxt), need_filter ? nf : vector<PF>{}, node.root_idx, lsum, sc});
            }
        }
        if (cut) break;
        if (static_cast<int>(next_beam.size()) > SEARCH_ENDGAME_BEAM) {
            partial_sort(next_beam.begin(), next_beam.begin() + SEARCH_ENDGAME_BEAM, next_beam.end(),
                         [](const BeamNode& a, const BeamNode& b) { return a.score > b.score; });
            next_beam.resize(SEARCH_ENDGAME_BEAM);
        }
        beam = move(next_beam);
    }
    auto best = max_element(beam.begin(), beam.end(),
                            [](const BeamNode& a, const BeamNode& b) { return a.score < b.score; });
    return best == beam.end() ? root_candidates.front() : root_candidates[best->root_idx];
}

vector<pair<double, pair<int, int>>> m2_top_opp_moves(
    const State& st, const ParticleFilterSmc& pf, int max_k, double min_prob = 0.01, int max_p = 512
) {
    auto cands = get_candidates(st, 1);
    if (cands.empty()) return {{1.0, st.pos[1]}};
    const auto dist = pf.predictive_distribution(st, 1, max_p);
    vector<pair<double, pair<int, int>>> items;
    items.reserve(cands.size());
    for (auto xy : cands) {
        items.push_back({static_cast<double>(dist[xy.first * N + xy.second]), xy});
    }
    sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    vector<pair<double, pair<int, int>>> out;
    double wsum = 0.0;
    const int lim = min(max_k, static_cast<int>(items.size()));
    for (int i = 0; i < lim; ++i) {
        if (i > 0 && items[i].first < min_prob) break;
        out.push_back(items[i]);
        wsum += items[i].first;
    }
    if (wsum <= 0.0) return {{1.0, items[0].second}};
    for (auto& kv : out) kv.first /= wsum;
    return out;
}

double m2_exact_last1_val(
    const State& st, const vector<pair<double, PII>>& opps, PII my_mv
) {
    vector<PII> mv(2);
    mv[0] = my_mv;
    double ev = 0.0;
    for (const auto& [w, omv] : opps) {
        mv[1] = omv;
        ev += w * official_score_f64(simulate_step(st, mv));
    }
    return ev;
}

PII m2_exact_last2_search(const State& st, const PF& pf) {
    auto cands = get_candidates(st, 0);
    if (cands.size() <= 1) return cands.empty() ? st.pos[0] : cands.front();
    const int rem = T - st.turn;
    PII best_mv = cands.front();
    double best_ev = -INFINITY;
    if (rem <= 1) {
        const auto opps1 = m2_top_opp_moves(st, pf, HW, 0.002, 1024);
        for (auto mv0 : cands) {
            const double ev = m2_exact_last1_val(st, opps1, mv0);
            if (ev > best_ev) { best_ev = ev; best_mv = mv0; }
        }
        return best_mv;
    }
    const auto opps = m2_top_opp_moves(st, pf, 6, 0.02, 512);
    vector<PF> next_pfs(opps.size(), pf);
    for (size_t j = 0; j < opps.size(); ++j) next_pfs[j].update(st, 1, opps[j].second);
    vector<PII> mv(2);
    for (auto mv0 : cands) {
        mv[0] = mv0;
        double ev = 0.0;
        for (size_t j = 0; j < opps.size(); ++j) {
            mv[1] = opps[j].second;
            const State ch = simulate_step(st, mv);
            auto c2 = get_candidates(ch, 0);
            if (c2.empty()) c2.push_back(ch.pos[0]);
            const auto opps2 = m2_top_opp_moves(ch, next_pfs[j], 12, 0.005, 256);
            double b2 = -INFINITY;
            for (auto m2 : c2) {
                const double v2 = m2_exact_last1_val(ch, opps2, m2);
                if (v2 > b2) b2 = v2;
            }
            ev += opps[j].first * b2;
        }
        if (ev > best_ev) { best_ev = ev; best_mv = mv0; }
    }
    return best_mv;
}

#ifdef AHC061_MC_HYB
PII mc_hyb_search(
    const PurePolicyValueModel& model, const State& st, const vector<PF>& pfilters,
    const vector<PII>& candidates, int count, const vector<float>& logits
) {
    auto logit = [&](PII mv) { return logits[mv.first * N + mv.second]; };
    const int rem = T - st.turn;
    if constexpr (SEARCH_MC_ENDGAME_TURNS >= 2) {
        if (rem >= 2 && rem <= SEARCH_MC_ENDGAME_TURNS) {
            ++g_stats.one_ply;
            return endgame_beam_search(model, st, pfilters, candidates, count, logits);
        }
    }
    ++g_stats.one_ply;
    const double reward_scale = 100000.0 * SEARCH_REWARD_STD_TABLE[(st.u - 1) * 7 + (st.m - 2)];
    vector<array<float, HW>> dists(st.m - 1);
    for (int p = 1; p < st.m; ++p) dists[p - 1] = pfilters[p - 1].predictive_distribution(st, p);
    auto sample_opp = [&](SplitMix64& rng, vector<PII>& mv) {
        for (int p = 1; p < st.m; ++p) {
            double u = rng.next_f64(), c = 0.0;
            int pick = HW - 1;
            for (int idx = 0; idx < HW; ++idx) {
                c += dists[p - 1][idx];
                if (c >= u) { pick = idx; break; }
            }
            mv[p] = {pick / N, pick % N};
        }
    };
    SplitMix64 rng(0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(st.turn + 1) * 0xbf58476d1ce4e5b9ULL);
    if (rem <= 1) {
        vector<double> acc(count, 0.0);
        vector<PII> mv(st.m);
        for (int s = 0; s < 64; ++s) {
            sample_opp(rng, mv);
            for (int i = 0; i < count; ++i) {
                mv[0] = candidates[i];
                acc[i] += official_score_f64(simulate_step(st, mv));
            }
        }
        int best = 0;
        for (int i = 1; i < count; ++i) if (acc[i] > acc[best]) best = i;
        return candidates[best];
    }

    const double now_ms = elapsed_ms();
    const int nn_cur = g_stats.policy + g_stats.value;
    const double nn_ms = (nn_cur >= 15) ? clamp(g_stats.nn_ms / static_cast<double>(nn_cur), 0.15, 3.0) : 0.45;
    const double non_nn = max(0.0, (now_ms - g_stats.t0_ms - g_stats.nn_ms) / max(1, st.turn + 1));
    const int eg_t = max(0, SEARCH_MC_ENDGAME_TURNS - 1);
    const double eg_res = (SEARCH_MC_ENDGAME_TURNS >= 2 ? (SEARCH_MC_ENDGAME_TURNS * 12.0 + 8.0) : 5.0) * nn_ms
        + eg_t * non_nn + 20.0;
    const int rem_t = max(1, T - st.turn - eg_t);
    const double avail = (SEARCH_TIME_LIMIT_MS - now_ms - eg_res) / rem_t - non_nn;
    const double k2_unit = SEARCH_MC_TWO_STEP_SAMPLES * (1.0 + SEARCH_TWO_STEP_CHILD_K) * nn_ms;
    const double cost_2ply = (SEARCH_MC_TWO_STEP_K >= 2) ? (SEARCH_MC_TWO_STEP_K * k2_unit) : 0.0;
    int S = SEARCH_MC_SAMPLES;
    while (S > 2 && avail < (1.0 + S * count) * nn_ms + cost_2ply + 0.12 * S * non_nn) --S;
    int k2_run = SEARCH_MC_TWO_STEP_K;
    while (k2_run >= 2 && avail < (1.0 + S * count) * nn_ms + k2_run * k2_unit + 0.12 * S * non_nn) --k2_run;

    vector<vector<PII>> scenarios(S, vector<PII>(st.m));
    for (int p = 1; p < st.m; ++p) {
        vector<int> strata(S);
        iota(strata.begin(), strata.end(), 0);
        for (int i = S - 1; i > 0; --i) {
            swap(strata[i], strata[static_cast<int>(rng.next_f64() * (i + 1))]);
        }
        for (int s = 0; s < S; ++s) {
            double u = (strata[s] + rng.next_f64()) / S, c = 0.0;
            int pick = st.pos[p].first * N + st.pos[p].second;
            for (int idx = 0; idx < HW; ++idx) {
                c += dists[p - 1][idx];
                if (dists[p - 1][idx] > 0) pick = idx;
                if (c > u) break;
            }
            scenarios[s][p] = {pick / N, pick % N};
        }
    }
    auto base_cf = compact_filters(pfilters, SEARCH_CHILD_PF_PARTICLES);
    vector<double> scores(count, 0.0);
    vector<PII> mv(st.m);
    vector<vector<PII>> sampled_mvs;
    vector<vector<PF>> sampled_cfs;
    for (int s = 0; s < S; ++s) {
        auto cf = base_cf;
        mv = scenarios[s];
        for (int p = 1; p < st.m; ++p) if (st.turn + 1 < T) cf[p - 1].update(st, p, mv[p]);
        const bool rot = (s & 1) != 0;
        for (int i = 0; i < count; ++i) {
            mv[0] = candidates[i];
            const State child = simulate_step(st, mv);
            double sc = round(official_score_f64(child)) / reward_scale;
            if (child.turn < T) {
                auto [cp, unused] = encode(child, get_candidates(child, 0), cf, 0, false);
                sc += SEARCH_GAMMA * forward_value_orient(
                    model, cp, build_critic_features(child, cf), child.pos[0], rot);
            }
            scores[i] += sc;
        }
        if (static_cast<int>(sampled_mvs.size()) < SEARCH_MC_TWO_STEP_SAMPLES) {
            sampled_mvs.push_back(mv);
            sampled_cfs.push_back(move(cf));
        }
    }
    for (int i = 0; i < count; ++i) {
        scores[i] = scores[i] / static_cast<double>(S) + SEARCH_POLICY_WEIGHT * logit(candidates[i]);
    }
    vector<int> order(count);
    iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });

    if (k2_run >= 2 && count >= 2 && st.turn + 1 < T) {
        const int k2 = min(k2_run, count);
        const int ns = min(SEARCH_MC_TWO_STEP_SAMPLES, static_cast<int>(sampled_mvs.size()));
        for (int r = 0; r < k2; ++r) {
            const int idx = order[r];
            double s2_sum = 0.0;
            for (int si = 0; si < ns; ++si) {
                auto mvm = sampled_mvs[si];
                const auto& child_filters = sampled_cfs[si];
                mvm[0] = candidates[idx];
                const State child = simulate_step(st, mvm);
                auto cands2 = get_candidates(child, 0);
                if (cands2.empty()) cands2.push_back(child.pos[0]);
                const int ck = min(SEARCH_TWO_STEP_CHILD_K, static_cast<int>(cands2.size()));
                if (static_cast<int>(cands2.size()) > 1) {
                    auto [p2, a2] = encode(child, cands2, child_filters);
                    auto l2 = forward_policy_tta(model, p2, a2, cands2, child.pos[0]);
                    partial_sort(cands2.begin(), cands2.begin() + ck, cands2.end(),
                                 [&](auto u, auto v) { return l2[u.first * N + u.second] > l2[v.first * N + v.second]; });
                }
                vector<PF> gc_filters;
                auto mv2 = predict_opponent_moves(child, child_filters, child.turn + 1 < T ? &gc_filters : nullptr);
                const double child_s = round(official_score_f64(child)) / reward_scale;
                double best_gc = -INFINITY;
                const bool rot = (si & 1) != 0;
                for (int j = 0; j < ck; ++j) {
                    mv2[0] = cands2[j];
                    const State gc = simulate_step(child, mv2);
                    double gc_val = round(official_score_f64(gc)) / reward_scale - child_s;
                    if (gc.turn < T) {
                        auto [gcp, unused2] = encode(gc, get_candidates(gc, 0), gc_filters, 0, false);
                        gc_val += SEARCH_GAMMA * forward_value_orient(
                            model, gcp, build_critic_features(gc, gc_filters), gc.pos[0], rot);
                    }
                    if (child_s + SEARCH_GAMMA * gc_val > best_gc) best_gc = child_s + SEARCH_GAMMA * gc_val;
                }
                s2_sum += best_gc;
            }
            const double s2 = s2_sum / static_cast<double>(ns) + SEARCH_POLICY_WEIGHT * logit(candidates[idx]);
            scores[idx] = (1.0 - SEARCH_MC_TWO_STEP_WEIGHT) * scores[idx] + SEARCH_MC_TWO_STEP_WEIGHT * s2;
        }
        sort(order.begin(), order.begin() + k2, [&](int a, int b) { return scores[a] > scores[b]; });
    }
    return candidates[order[0]];
}
#endif

PII choose_action(
    const PurePolicyValueModel& model, const State& st, const vector<PF>& pfilters
) {
    if (g_stats.t0_ms < 0.0) g_stats.t0_ms = elapsed_ms();
    auto candidates = get_candidates(st, 0);
    if (candidates.size() <= 1) return candidates.empty() ? st.pos[0] : candidates.front();
#ifdef AHC061_MC_HYB
    if (st.m >= 3 && st.turn == T - 1) {
        return mc_hyb_search(model, st, pfilters, candidates, static_cast<int>(candidates.size()), {});
    }
#endif
#ifdef AHC061_U1M2_DEDICATED
    if (st.u == 1 && st.m == 2) {
        ++g_stats.one_ply;
        if ((T - st.turn) <= 2) return u1m2::exact_last2(model, st, pfilters[0]);
        return u1m2::search_u1m2(model, st, pfilters);
    }
#endif

    auto [planes, af] = encode(st, candidates, pfilters);
    const auto logits = forward_policy_tta(model, planes, af, candidates, st.pos[0]);
    auto logit = [&](pair<int, int> move) { return logits[move.first * N + move.second]; };
    const int count = min(SEARCH_TOP_K, static_cast<int>(candidates.size()));
    partial_sort(candidates.begin(), candidates.begin() + count, candidates.end(),
                 [&](auto a, auto b) { return logit(a) > logit(b); });

    if constexpr (SEARCH_M2_EXACT_LAST2) {
        if (st.m == 2 && (T - st.turn) <= 2) {
            ++g_stats.one_ply;
            return m2_exact_last2_search(st, pfilters[0]);
        }
    }

    const double elapsed = elapsed_ms();
    const int nn_done = g_stats.policy + g_stats.value;
    const double ms_per_nn = (nn_done >= 15) ? clamp(g_stats.nn_ms / static_cast<double>(nn_done), 0.15, 3.0) : 0.45;
    const double non_nn_t = max(0.0, (elapsed - g_stats.t0_ms - g_stats.nn_ms) / max(1, st.turn + 1));
    if (elapsed + (max(1.0, 1.2 * SEARCH_POLICY_TTA * ms_per_nn) + non_nn_t) * (T - st.turn) >= SEARCH_TIME_LIMIT_MS) {
        ++g_stats.time_skip;
        return candidates.front();
    }

#ifdef AHC061_MC_HYB
    if (st.u >= SEARCH_MC_MIN_U && st.m >= SEARCH_MC_MIN_M) {
        return mc_hyb_search(model, st, pfilters, candidates, count, logits);
    }
#endif

    if constexpr (SEARCH_ENDGAME_TURNS >= 2) {
        const int rem = T - st.turn;
        if (rem >= 2 && rem <= SEARCH_ENDGAME_TURNS) {
            ++g_stats.one_ply;
            return endgame_beam_search(model, st, pfilters, candidates, count, logits);
        }
    }

    if constexpr (SEARCH_SKIP_PROB < 1.0) {
        const float max_l = logit(candidates.front());
        double sum_exp = 0.0;
        for (auto mv : candidates) sum_exp += exp(static_cast<double>(logit(mv) - max_l));
        if (1.0 / sum_exp >= SEARCH_SKIP_PROB) return candidates.front();
    }

    vector<PF> child_filters;
    auto moves = predict_opponent_moves(st, pfilters, &child_filters);

    ++g_stats.one_ply;
    const double reward_scale = 100000.0 * SEARCH_REWARD_STD_TABLE[(st.u - 1) * 7 + (st.m - 2)];
    const bool use_two_step = (SEARCH_TWO_STEP_K >= 2 && count >= 2 && st.m <= SEARCH_TWO_STEP_MAX_M);
    vector<double> scores(count);
    vector<State> children;
    if (use_two_step) children.reserve(count);
    for (int i = 0; i < count; ++i) {
        moves[0] = candidates[i];
        const State child = simulate_step(st, moves);
        double score = round(official_score_f64(child)) / reward_scale
            + SEARCH_POLICY_WEIGHT * logit(moves[0]);
        if (child.turn < T) {
            auto [child_planes, unused] = encode(child, get_candidates(child, 0), child_filters, 0, false);
            score += SEARCH_GAMMA * forward_value_tta(
                model, child_planes, build_critic_features(child, child_filters), child.pos[0]);
        }
        scores[i] = score;
        if (use_two_step) children.push_back(child);
    }

    vector<int> order(count);
    iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });

    if (use_two_step) {
        const int k2 = min(SEARCH_TWO_STEP_K, count);
        const double gap = scores[order[0]] - scores[order[1]];
        const double now_ms = elapsed_ms();
        const int nn_cur = g_stats.policy + g_stats.value;
        const double nn_ms = (nn_cur >= 15) ? clamp(g_stats.nn_ms / static_cast<double>(nn_cur), 0.15, 3.0) : 0.45;
        const double non_nn = max(0.0, (now_ms - g_stats.t0_ms - g_stats.nn_ms) / max(1, st.turn + 1));
        const int eg_t = max(0, SEARCH_ENDGAME_TURNS - 1);
        const double eg_res = (SEARCH_ENDGAME_TURNS >= 2 ? (SEARCH_ENDGAME_TURNS * 18.0 * SEARCH_POLICY_TTA + 15.0) : 10.0) * nn_ms + eg_t * non_nn + 25.0;
        const double rem_ms = SEARCH_TIME_LIMIT_MS - now_ms - eg_res;
        const int rem_t = max(1, T - st.turn - eg_t);
        const double per_t = rem_ms / rem_t - non_nn;
        const double min_1ply = (SEARCH_POLICY_TTA + SEARCH_TOP_K * SEARCH_VALUE_TTA) * nn_ms;
        const double need_per_k2 = (SEARCH_POLICY_TTA + SEARCH_TWO_STEP_CHILD_K * SEARCH_VALUE_TTA) * nn_ms + 0.15 * non_nn;
        int k2_run = k2;
        while (k2_run >= 2 && per_t < min_1ply + k2_run * need_per_k2) --k2_run;
        if (st.turn + 1 < T && gap <= SEARCH_TWO_STEP_GAP && k2_run >= 2) {
            for (int r = 0; r < k2_run; ++r) {
                const int idx = order[r];
                const State& child = children[idx];
                auto cands2 = get_candidates(child, 0);
                if (cands2.empty()) cands2.push_back(child.pos[0]);
                const bool do_three = (st.turn >= SEARCH_LATE_THREE_STEP_TURN && child.turn + 1 < T
                    && per_t >= min_1ply + k2_run * need_per_k2 + (2.5 * SEARCH_VALUE_TTA * k2_run) * nn_ms);
                const int ck = min(do_three ? 2 : SEARCH_TWO_STEP_CHILD_K, static_cast<int>(cands2.size()));
                vector<float> logits2;
                if (static_cast<int>(cands2.size()) > 1) {
                    auto [p2, a2] = encode(child, cands2, child_filters);
                    logits2 = forward_policy_tta(model, p2, a2, cands2, child.pos[0]);
                    partial_sort(cands2.begin(), cands2.begin() + ck, cands2.end(),
                                 [&](auto u, auto v) { return logits2[u.first * N + u.second] > logits2[v.first * N + v.second]; });
                }
                vector<PF> gc_filters;
                auto mv2 = predict_opponent_moves(child, child_filters, child.turn + 1 < T ? &gc_filters : nullptr);
                const double child_s = round(official_score_f64(child)) / reward_scale;
                double best_gc = -INFINITY;
                for (int j = 0; j < ck; ++j) {
                    mv2[0] = cands2[j];
                    const State gc = simulate_step(child, mv2);
                    const double gc_s = round(official_score_f64(gc)) / reward_scale;
                    double gc_val = gc_s - child_s;
                    if (do_three && gc.turn < T) {
                        auto cands3 = get_candidates(gc, 0);
                        if (cands3.empty()) cands3.push_back(gc.pos[0]);
                        const int ck3 = min(2, static_cast<int>(cands3.size()));
                        if (static_cast<int>(cands3.size()) > 1) {
                            auto [p3, a3] = encode(gc, cands3, gc_filters);
                            const auto l3 = forward_policy_tta(model, p3, a3, cands3, gc.pos[0]);
                            partial_sort(cands3.begin(), cands3.begin() + ck3, cands3.end(),
                                         [&](auto u, auto v) { return l3[u.first * N + u.second] > l3[v.first * N + v.second]; });
                        }
                        vector<PF> ggc_filters;
                        auto mv3 = predict_opponent_moves(gc, gc_filters, gc.turn + 1 < T ? &ggc_filters : nullptr);
                        double best_ggc = -INFINITY;
                        for (int q = 0; q < ck3; ++q) {
                            mv3[0] = cands3[q];
                            const State ggc = simulate_step(gc, mv3);
                            double ggc_val = round(official_score_f64(ggc)) / reward_scale - gc_s;
                            if (ggc.turn < T) {
                                auto [ggc_p, unused3] = encode(ggc, get_candidates(ggc, 0), ggc_filters, 0, false);
                                ggc_val += SEARCH_GAMMA * forward_value_tta(
                                    model, ggc_p, build_critic_features(ggc, ggc_filters), ggc.pos[0]);
                            }
                            if (ggc_val > best_ggc) best_ggc = ggc_val;
                        }
                        gc_val += SEARCH_GAMMA * best_ggc;
                    } else if (gc.turn < T) {
                        auto [gc_planes, unused2] = encode(gc, get_candidates(gc, 0), gc_filters, 0, false);
                        gc_val += SEARCH_GAMMA * forward_value_tta(
                            model, gc_planes, build_critic_features(gc, gc_filters), gc.pos[0]);
                    }
                    double gc_score = child_s + SEARCH_GAMMA * gc_val;
                    if (!logits2.empty()) {
                        gc_score += SEARCH_TWO_STEP_CHILD_PW * logits2[mv2[0].first * N + mv2[0].second];
                    }
                    if (gc_score > best_gc) best_gc = gc_score;
                }
                const double s2 = best_gc + SEARCH_POLICY_WEIGHT * logit(candidates[idx]);
                scores[idx] = (1.0 - SEARCH_TWO_STEP_WEIGHT) * scores[idx] + SEARCH_TWO_STEP_WEIGHT * s2;
            }
            sort(order.begin(), order.begin() + k2_run, [&](int a, int b) { return scores[a] > scores[b]; });
        }
    }
    return candidates[order[0]];
}
