// Standalone CPU inference for the AHC061 token policy and critic.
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
            for (int r = 0; r < rows; ++r) {
                float* weights = scores + r * PAD_TOKENS;
                float peak = -numeric_limits<float>::infinity();
                for (int t = 0; t < TOKENS; ++t)
                    if (present[t]) peak = max(peak, weights[t]);
                float sum = 0.0f;
                for (int t = 0; t < TOKENS; ++t) {
                    weights[t] = present[t] ? expf((weights[t] - peak) / sqrtf(float(HEAD_DIM))) : 0.0f;
                    sum += weights[t];
                }
                fill(weights + TOKENS, weights + PAD_TOKENS, 0.0f);
                const float inv_sum = 1.0f / sum;
                for (int t = 0; t < TOKENS; ++t) weights[t] *= inv_sum;
            }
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
    vector<float> stem_weight, stem_bias, player_ids;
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
            float stem[WIDTH];
            copy_n(stem_bias.data(), WIDTH, stem);
            for (int dx = -1; dx <= 1; ++dx) {
                const int row = t / N + dx;
                if (row < 0 || row >= N) continue;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int col = t % N + dy;
                    if (col < 0 || col >= N) continue;
                    const int kernel = (dx + 1) * 3 + dy + 1;
                    for (int c = 0; c < WIDTH; ++c)
                        stem[c] += cells[(row * N + col) * WIDTH + c] * stem_weight[c * 9 + kernel];
                }
            }
#if AHC_USE_AVX2
            for (int c = 0; c < WIDTH; c += 8)
                _mm256_storeu_ps(tokens + t * WIDTH + c, _mm256_add_ps(
                    _mm256_loadu_ps(cells + t * WIDTH + c), fast_gelu_avx2(_mm256_loadu_ps(stem + c))));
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
        fill_n(pooled + WIDTH, WIDTH, -numeric_limits<float>::infinity());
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

        vector<float> logits(HW, -numeric_limits<float>::infinity());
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
