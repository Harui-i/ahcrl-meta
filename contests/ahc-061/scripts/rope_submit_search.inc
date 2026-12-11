struct SearchStats {
    int policy = 0;
    int one_ply = 0;
    int value = 0;
    int time_skip = 0;
} g_stats;

pair<int, int> choose_action(
    const PurePolicyValueModel& model, const State& st, const vector<ParticleFilterSmc>& pfilters
) {
    auto candidates = get_candidates(st, 0);
    if (candidates.size() <= 1) return candidates.empty() ? st.pos[0] : candidates.front();

    auto [planes, af] = encode(st, candidates, pfilters);
    const auto logits = model.forward_policy(planes, af);
    ++g_stats.policy;
    auto logit = [&](pair<int, int> move) { return logits[move.first * N + move.second]; };
    const int count = min(SEARCH_TOP_K, static_cast<int>(candidates.size()));
    partial_sort(candidates.begin(), candidates.begin() + count, candidates.end(),
                 [&](auto a, auto b) { return logit(a) > logit(b); });

    const double elapsed = chrono::duration<double, milli>(chrono::steady_clock::now() - g_start_time).count();
    if (elapsed + 3.0 * (T - st.turn) >= SEARCH_TIME_LIMIT_MS) {
        ++g_stats.time_skip;
        return candidates.front();
    }

    vector<pair<int, int>> moves(st.m);
    auto child_filters = pfilters;
    for (int p = 1; p < st.m; ++p) {
        const auto distribution = pfilters[p - 1].predictive_distribution(st, p);
        const auto best = max_element(distribution.rbegin(), distribution.rend());
        const int index = static_cast<int>(distribution.rend() - best) - 1;
        moves[p] = {index / N, index % N};
        // Every child shares this same joint opponent move.
        if (st.turn + 1 < T) child_filters[p - 1].update(st, p, moves[p]);
    }

    ++g_stats.one_ply;
    double best_score = -numeric_limits<double>::infinity();
    auto action = candidates.front();
    for (int i = 0; i < count; ++i) {
        moves[0] = candidates[i];
        const State child = simulate_step(st, moves);
        // Subtracting the current score would add the same constant to each candidate.
        double score = round(official_score_f64(child)) / (100000.0 * SEARCH_REWARD_STD)
            + SEARCH_POLICY_WEIGHT * logit(moves[0]);
        if (child.turn < T) {
            auto [child_planes, unused] = encode(child, get_candidates(child, 0), child_filters, 0, false);
            score += SEARCH_GAMMA * model.forward_value(child_planes, build_critic_features(child, child_filters));
            ++g_stats.value;
        }
        if (score > best_score) {
            best_score = score;
            action = moves[0];
        }
    }
    return action;
}
