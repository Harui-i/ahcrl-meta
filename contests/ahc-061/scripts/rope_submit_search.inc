struct SearchStats {
    int policy = 0;
    int one_ply = 0;
    int value = 0;
    int time_skip = 0;
} g_stats;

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
        return model.forward_policy(planes, af);
    } else {
        const int* syms = d4_syms(SEARCH_POLICY_TTA);
        vector<float> acc(HW, -numeric_limits<float>::infinity());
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
        const float inv = 1.0f / static_cast<float>(SEARCH_POLICY_TTA);
        for (auto [r, c] : candidates) acc[r * N + c] *= inv;
        return acc;
    }
}

float forward_value_tta(
    const PurePolicyValueModel& model, vector<float>& planes,
    const array<float, MAX_PLAYERS * 5>& cf, pair<int, int> pos0
) {
    if constexpr (SEARCH_VALUE_TTA <= 1) {
        ++g_stats.value;
        return model.forward_value(planes, cf);
    } else {
        const int* syms = d4_syms(SEARCH_VALUE_TTA);
        float sum = 0.0f;
        for (int i = 0; i < SEARCH_VALUE_TTA; ++i) {
            auto p = apply_d4_planes(planes, syms[i], pos0);
            sum += model.forward_value(p, cf);
            ++g_stats.value;
        }
        return sum / static_cast<float>(SEARCH_VALUE_TTA);
    }
}

vector<pair<int, int>> predict_opponent_moves(
    const State& st, const vector<ParticleFilterSmc>& pfilters, vector<ParticleFilterSmc>* next_filters
) {
    vector<pair<int, int>> moves(st.m);
    if (next_filters) *next_filters = pfilters;
    for (int p = 1; p < st.m; ++p) {
        const auto distribution = pfilters[p - 1].predictive_distribution(st, p);
        const auto best = max_element(distribution.rbegin(), distribution.rend());
        const int index = static_cast<int>(distribution.rend() - best) - 1;
        moves[p] = {index / N, index % N};
        if (next_filters && st.turn + 1 < T) (*next_filters)[p - 1].update(st, p, moves[p]);
    }
    return moves;
}

pair<int, int> endgame_beam_search(
    const PurePolicyValueModel& model, const State& st, const vector<ParticleFilterSmc>& pfilters,
    const vector<pair<int, int>>& root_candidates, int root_count, const vector<float>& root_logits
) {
    struct BeamNode {
        State st;
        vector<ParticleFilterSmc> filters;
        int root_idx;
        double logit_sum;
        double score;
    };
    const double reward_scale = 100000.0 * SEARCH_REWARD_STD_TABLE[(st.u - 1) * 7 + (st.m - 2)];
    vector<ParticleFilterSmc> child_filters;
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
                sc += SEARCH_GAMMA * forward_value_tta(
                    model, cp, build_critic_features(child, child_filters), child.pos[0]);
            }
        }
        beam.push_back({move(child), child_filters, i, 0.0, sc});
    }
    while (!beam.empty() && beam.front().st.turn < T) {
        const double elapsed = chrono::duration<double, milli>(chrono::steady_clock::now() - g_start_time).count();
        if (elapsed + 25.0 >= SEARCH_TIME_LIMIT_MS) break;
        vector<BeamNode> next_beam;
        for (const auto& node : beam) {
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
            vector<ParticleFilterSmc> nf;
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
                        sc += SEARCH_GAMMA * forward_value_tta(
                            model, np, build_critic_features(nxt, nf), nxt.pos[0]);
                    }
                }
                next_beam.push_back({move(nxt), need_filter ? nf : vector<ParticleFilterSmc>{}, node.root_idx, lsum, sc});
            }
        }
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

inline pair<int, int> fast_opp_move(const State& st, int p, const Particle& mp) {
    auto cands = get_candidates(st, p);
    if (cands.empty()) return st.pos[p];
    double best = -1.0;
    pair<int, int> best_mv = cands.front();
    for (auto [x, y] : cands) {
        const int o = st.owner[x][y];
        double w = 0.0;
        if (o == -1) w = mp.wa;
        else if (o == p) w = (st.level[x][y] < st.u) ? mp.wb : 0.0;
        else w = (st.level[x][y] == 1) ? mp.wc : mp.wd;
        const double sc = w * st.values[x][y];
        if (sc > best) {
            best = sc;
            best_mv = {x, y};
        }
    }
    return best_mv;
}

inline uint64_t fast_state_hash(const State& st) {
    uint64_t h = 14695981039346656037ULL;
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) {
            h ^= static_cast<uint64_t>(st.owner[r][c] + 2);
            h *= 1099511628211ULL;
        }
    }
    for (int p = 0; p < st.m; ++p) {
        h ^= static_cast<uint64_t>(st.pos[p].first * 10 + st.pos[p].second + 1);
        h *= 1099511628211ULL;
    }
    return h;
}

inline vector<pair<int, int>> u1_top_heuristic_moves(const State& st, int max_k) {
    auto cands = get_candidates(st, 0);
    if (cands.empty()) return {st.pos[0]};
    if (static_cast<int>(cands.size()) <= max_k) return cands;
    int pscores[MAX_PLAYERS]{};
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c)
            if (st.owner[r][c] >= 0) pscores[st.owner[r][c]] += st.values[r][c] * st.level[r][c];
    int top_opp = 1;
    for (int p = 2; p < st.m; ++p)
        if (pscores[p] > pscores[top_opp]) top_opp = p;
    auto hscore = [&](pair<int, int> mv) {
        const int o = st.owner[mv.first][mv.second];
        const double v = st.values[mv.first][mv.second];
        if (o == top_opp) return 2.2 * v;
        if (o > 0) return 1.3 * v;
        if (o == -1) return 1.0 * v;
        return 0.01 * v;
    };
    partial_sort(cands.begin(), cands.begin() + max_k, cands.end(),
                 [&](auto a, auto b) { return hscore(a) > hscore(b); });
    cands.resize(max_k);
    return cands;
}

pair<int, int> u1_fast_beam_search(
    const State& st, const vector<ParticleFilterSmc>& pfilters,
    const vector<pair<int, int>>& root_candidates, int root_count, const vector<float>& root_logits
) {
    struct FastNode {
        State st;
        int root_idx;
        double score;
        uint64_t hash;
    };
    vector<Particle> mp(st.m);
    for (int p = 1; p < st.m; ++p) mp[p] = pfilters[p - 1].mean();
    const double reward_scale = 100000.0 * SEARCH_REWARD_STD_TABLE[(st.u - 1) * 7 + (st.m - 2)];
    vector<pair<int, int>> root_moves(st.m);
    for (int p = 1; p < st.m; ++p) root_moves[p] = fast_opp_move(st, p, mp[p]);

    vector<FastNode> beam;
    beam.reserve(root_count);
    for (int i = 0; i < root_count; ++i) {
        root_moves[0] = root_candidates[i];
        State child = simulate_step(st, root_moves);
        const double sc = round(official_score_f64(child)) / reward_scale
            + SEARCH_U1_BEAM_PW * root_logits[root_candidates[i].first * N + root_candidates[i].second];
        const uint64_t h = fast_state_hash(child);
        beam.push_back({move(child), i, sc, h});
    }
    while (!beam.empty() && beam.front().st.turn < T) {
        const double elapsed = chrono::duration<double, milli>(chrono::steady_clock::now() - g_start_time).count();
        if (elapsed + 20.0 >= SEARCH_TIME_LIMIT_MS) break;
        vector<FastNode> next_beam;
        next_beam.reserve(beam.size() * SEARCH_U1_BEAM_K);
        for (const auto& node : beam) {
            auto cands = u1_top_heuristic_moves(node.st, SEARCH_U1_BEAM_K);
            vector<pair<int, int>> mv(st.m);
            for (int p = 1; p < st.m; ++p) mv[p] = fast_opp_move(node.st, p, mp[p]);
            const double rbonus = SEARCH_U1_BEAM_PW
                * root_logits[root_candidates[node.root_idx].first * N + root_candidates[node.root_idx].second];
            for (auto cand : cands) {
                mv[0] = cand;
                State nxt = simulate_step(node.st, mv);
                const double sc = round(official_score_f64(nxt)) / reward_scale + rbonus;
                const uint64_t h = fast_state_hash(nxt);
                next_beam.push_back({move(nxt), node.root_idx, sc, h});
            }
        }
        sort(next_beam.begin(), next_beam.end(),
             [](const FastNode& a, const FastNode& b) { return a.score > b.score; });
        vector<FastNode> dedup;
        dedup.reserve(min(static_cast<int>(next_beam.size()), SEARCH_U1_BEAM_WIDTH));
        unordered_map<uint64_t, bool> seen;
        seen.reserve(SEARCH_U1_BEAM_WIDTH * 2);
        for (auto& nd : next_beam) {
            if (seen.emplace(nd.hash, true).second) {
                dedup.push_back(move(nd));
                if (static_cast<int>(dedup.size()) >= SEARCH_U1_BEAM_WIDTH) break;
            }
        }
        beam = move(dedup);
    }
    return beam.empty() ? root_candidates.front() : root_candidates[beam.front().root_idx];
}

pair<int, int> choose_action(
    const PurePolicyValueModel& model, const State& st, const vector<ParticleFilterSmc>& pfilters
) {
    auto candidates = get_candidates(st, 0);
    if (candidates.size() <= 1) return candidates.empty() ? st.pos[0] : candidates.front();

    auto [planes, af] = encode(st, candidates, pfilters);
    const auto logits = forward_policy_tta(model, planes, af, candidates, st.pos[0]);
    auto logit = [&](pair<int, int> move) { return logits[move.first * N + move.second]; };
    const int count = min(SEARCH_TOP_K, static_cast<int>(candidates.size()));
    partial_sort(candidates.begin(), candidates.begin() + count, candidates.end(),
                 [&](auto a, auto b) { return logit(a) > logit(b); });

    const double elapsed = chrono::duration<double, milli>(chrono::steady_clock::now() - g_start_time).count();
    if (elapsed + max(3.0, 1.0 * SEARCH_POLICY_TTA) * (T - st.turn) >= SEARCH_TIME_LIMIT_MS) {
        ++g_stats.time_skip;
        return candidates.front();
    }

    if constexpr (SEARCH_U1_FAST_BEAM_TURNS >= 2) {
        if (st.u == 1 && st.m <= SEARCH_U1_FAST_BEAM_MAX_M
            && (T - st.turn) >= 2 && (T - st.turn) <= SEARCH_U1_FAST_BEAM_TURNS) {
            ++g_stats.one_ply;
            const int rc = min(max(count, 8), static_cast<int>(candidates.size()));
            if (rc > count) {
                partial_sort(candidates.begin() + count, candidates.begin() + rc, candidates.end(),
                             [&](auto a, auto b) { return logit(a) > logit(b); });
            }
            return u1_fast_beam_search(st, pfilters, candidates, rc, logits);
        }
    }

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

    vector<ParticleFilterSmc> child_filters;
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
        const double now_ms = chrono::duration<double, milli>(chrono::steady_clock::now() - g_start_time).count();
        if (st.turn + 1 < T && gap <= SEARCH_TWO_STEP_GAP
            && now_ms + 15.0 + max(3.0, 1.0 * SEARCH_POLICY_TTA) * (T - st.turn) < SEARCH_TIME_LIMIT_MS) {
            for (int r = 0; r < k2; ++r) {
                const int idx = order[r];
                const State& child = children[idx];
                auto cands2 = get_candidates(child, 0);
                if (cands2.empty()) cands2.push_back(child.pos[0]);
                const bool do_three = (st.turn >= SEARCH_LATE_THREE_STEP_TURN && child.turn + 1 < T);
                const int ck = min(do_three ? 2 : SEARCH_TWO_STEP_CHILD_K, static_cast<int>(cands2.size()));
                vector<float> logits2;
                if (static_cast<int>(cands2.size()) > 1) {
                    auto [p2, a2] = encode(child, cands2, child_filters);
                    logits2 = forward_policy_tta(model, p2, a2, cands2, child.pos[0]);
                    partial_sort(cands2.begin(), cands2.begin() + ck, cands2.end(),
                                 [&](auto u, auto v) { return logits2[u.first * N + u.second] > logits2[v.first * N + v.second]; });
                }
                vector<ParticleFilterSmc> gc_filters;
                auto mv2 = predict_opponent_moves(child, child_filters, child.turn + 1 < T ? &gc_filters : nullptr);
                const double child_s = round(official_score_f64(child)) / reward_scale;
                double best_gc = -numeric_limits<double>::infinity();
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
                        vector<ParticleFilterSmc> ggc_filters;
                        auto mv3 = predict_opponent_moves(gc, gc_filters, gc.turn + 1 < T ? &ggc_filters : nullptr);
                        double best_ggc = -numeric_limits<double>::infinity();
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
            sort(order.begin(), order.begin() + k2, [&](int a, int b) { return scores[a] > scores[b]; });
        }
    }
    return candidates[order[0]];
}
