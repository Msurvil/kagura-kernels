#include "internal.hpp"
#include "team.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace vnni_draft {
namespace {

struct Cache {
    std::vector<float> keys, values;
};

bool better(Candidate a, Candidate b) noexcept {
    return a.logit > b.logit || (a.logit == b.logit && a.token < b.token);
}

// Online log-sum-exp and bounded insertion. Only the best k rows per worker
// survive the projection, but every scored row contributes probability mass.
struct alignas(64) Summary {
    std::array<Candidate, max_top_k> best{};
    std::size_t count = 0;
    double mass = 0;
    float peak = -std::numeric_limits<float>::infinity();

    void add_mass(float logit, double weight) noexcept {
        if (logit > peak) {
            mass = mass * std::exp(static_cast<double>(peak) - logit) + weight;
            peak = logit;
        } else {
            mass += weight * std::exp(static_cast<double>(logit) - peak);
        }
    }

    void insert(Candidate c, std::size_t k) noexcept {
        if (count == k && !better(c, best[k - 1])) return;
        if (count < k) ++count;
        auto index = count - 1;
        while (index && better(c, best[index - 1])) {
            best[index] = best[index - 1];
            --index;
        }
        best[index] = c;
    }
};

void rotate(float* head, const float* angles, std::size_t dim) noexcept {
    for (std::size_t i = 0; i < dim; i += 2) {
        const float x = head[i], y = head[i + 1];
        head[i] = x * angles[i] - y * angles[i + 1];
        head[i + 1] = x * angles[i + 1] + y * angles[i];
    }
}

} // namespace

struct Session::Impl {
    const Model& model;
    const Shape s;
    const Backend backend;
    const detail::Kernel kernel;
    std::size_t pos = 0;
    std::vector<float> hidden, residual, qkv, attention, scores, angles;
    // Separate output prevents SwiGLU writers racing with gate/up readers.
    std::vector<Q8> activation, intermediate;
    std::array<Cache, layer_count> cache;
    std::vector<Summary> summaries;
    detail::Team team;

    Impl(const Model& m, Config cfg)
        : model(m), s(m.shape),
          backend(cfg.backend == Backend::automatic ? best_backend() : cfg.backend),
          kernel(detail::resolve(backend)), hidden(s.hidden), residual(s.hidden),
          qkv((s.heads + 2) * s.head_dim), attention(s.heads * s.head_dim),
          scores(s.context), angles(s.context * s.head_dim),
          activation(blocks_for(std::max({s.hidden, s.intermediate, attention.size()}))),
          intermediate(activation.size()), summaries(cfg.threads), team(cfg.threads, cfg.tile_rows) {
        for (auto& c : cache) {
            c.keys.resize(angles.size());
            c.values.resize(angles.size());
        }
        for (std::size_t i = 0; i < s.head_dim; i += 2) {
            const double frequency = std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(s.head_dim));
            for (std::size_t t = 0; t < s.context; ++t) {
                const double angle = static_cast<double>(t) * frequency;
                angles[t * s.head_dim + i] = static_cast<float>(std::cos(angle));
                angles[t * s.head_dim + i + 1] = static_cast<float>(std::sin(angle));
            }
        }
    }

    void check_input(std::uint32_t token, std::size_t steps, Selection sel) const {
        if (token >= s.vocabulary) throw std::out_of_range("token outside vocabulary");
        if (steps > s.context - pos) throw std::length_error("insufficient KV cache space");
        const auto ids = sel.shortlist;
        const auto rows = ids.empty() ? s.vocabulary : ids.size();
        if (!sel.top_k || sel.top_k > std::min(max_top_k, rows))
            throw std::invalid_argument("invalid top_k");
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] >= s.vocabulary || (i && ids[i] <= ids[i - 1]))
                throw std::invalid_argument("invalid shortlist");
        }
    }

    // Add the previous projection and reduce in one pass. Emit Q8 directly
    // from normalized blocks, shared by all rows of the next projection.
    void normalize(const std::vector<float>& gain, bool add_residual) {
        float square_sum = 0;
        for (std::size_t i = 0; i < s.hidden; ++i) {
            if (add_residual) hidden[i] += residual[i];
            square_sum += hidden[i] * hidden[i];
        }
        const float inv = 1.0f / std::sqrt(square_sum / static_cast<float>(s.hidden) + 1e-5f);
        for (std::size_t i = 0; i < s.hidden; i += block_size) {
            float block[block_size];
            const auto n = std::min(block_size, s.hidden - i);
            for (std::size_t j = 0; j < n; ++j)
                block[j] = hidden[i + j] * inv * gain[i + j];
            detail::quantize_block(block, n, activation[i / block_size]);
        }
    }

    void project(const Matrix& m, float* output) {
        const auto stride = blocks_for(m.columns());
        const auto* rows = m.blocks().data();
        team.run(m.rows(), [&](std::size_t first, std::size_t end, std::size_t) {
            for (std::size_t i = first; i < end; ++i)
                output[i] = kernel(rows + i * stride, activation.data(), stride);
        });
    }

    void attend(Cache& kv) {
        const auto d = s.head_dim;
        auto* key = kv.keys.data() + pos * d;
        const auto* phase = angles.data() + pos * d;
        std::copy_n(qkv.data() + attention.size(), d, key);
        std::copy_n(qkv.data() + attention.size() + d, d, kv.values.data() + pos * d);
        rotate(key, phase, d);
        const float scale = 1.0f / std::sqrt(static_cast<float>(d));
        for (std::size_t h = 0; h < s.heads; ++h) {
            auto* query = qkv.data() + h * d;
            rotate(query, phase, d);
            float peak = -std::numeric_limits<float>::infinity();
            for (std::size_t t = 0; t <= pos; ++t) {
                float sum = 0;
                for (std::size_t j = 0; j < d; ++j)
                    sum += query[j] * kv.keys[t * d + j];
                scores[t] = sum * scale;
                peak = std::max(peak, scores[t]);
            }
            float denom = 0;
            for (std::size_t t = 0; t <= pos; ++t) {
                scores[t] = std::exp(scores[t] - peak);
                denom += scores[t];
            }
            auto* out = attention.data() + h * d;
            std::fill_n(out, d, 0.0f);
            for (std::size_t t = 0; t <= pos; ++t) {
                const float probability = scores[t] / denom;
                for (std::size_t j = 0; j < d; ++j)
                    out[j] += probability * kv.values[t * d + j];
            }
        }
        for (std::size_t i = 0; i < attention.size(); i += block_size)
            detail::quantize_block(attention.data() + i, std::min(block_size, attention.size() - i),
                                   activation[i / block_size]);
    }

    void swiglu(const Layer& layer) {
        const auto stride = blocks_for(s.hidden);
        const auto* gate = layer.gate.blocks().data();
        const auto* up = layer.up.blocks().data();
        team.run(s.intermediate, [&](std::size_t first, std::size_t end, std::size_t) {
            for (auto i = first; i < end; i += block_size) {
                float block[block_size];
                const auto n = std::min(block_size, end - i);
                for (std::size_t j = 0; j < n; ++j) {
                    const auto offset = (i + j) * stride;
                    const float g = kernel(gate + offset, activation.data(), stride);
                    const float u = kernel(up + offset, activation.data(), stride);
                    block[j] = (g / (1.0f + std::exp(-g))) * u;
                }
                detail::quantize_block(block, n, intermediate[i / block_size]);
            }
        });
        activation.swap(intermediate);
    }

    void consume(std::uint32_t token) {
        detail::decode(model.embedding.row(token).data(), hidden.data(), s.hidden);
        for (std::size_t i = 0; i < layer_count; ++i) {
            const auto& layer = model.layers[i];
            normalize(layer.attention_norm, i != 0);
            project(layer.qkv, qkv.data());
            attend(cache[i]);
            project(layer.output, residual.data());
            normalize(layer.ffn_norm, true);
            swiglu(layer);
            project(layer.down, residual.data());
        }
        ++pos;
    }

    Prediction predict(std::uint32_t input, Selection sel) {
        consume(input);
        normalize(model.final_norm, true);
        for (auto& summary : summaries) summary = {};
        const auto stride = blocks_for(s.hidden);
        const auto* rows = model.head.blocks().data();
        const auto ids = sel.shortlist;
        team.run(ids.empty() ? s.vocabulary : ids.size(),
                 [&](std::size_t first, std::size_t end, std::size_t worker) {
            auto& local = summaries[worker];
            for (auto i = first; i < end; ++i) {
                const auto id = ids.empty() ? static_cast<std::uint32_t>(i) : ids[i];
                const float logit = kernel(rows + id * stride, activation.data(), stride);
                local.add_mass(logit, 1.0);
                local.insert({id, logit}, sel.top_k);
            }
        });
        Summary total;
        for (const auto& local : summaries) {
            if (!local.count) continue;
            total.add_mass(local.peak, local.mass);
            for (std::size_t i = 0; i < local.count; ++i)
                total.insert(local.best[i], sel.top_k);
        }
        return {total.best, total.count, static_cast<float>(1.0 / total.mass)};
    }
};

Session::Session(const Model& model, Config cfg) {
    if (!cfg.threads || cfg.threads > 256 || !cfg.tile_rows || cfg.tile_rows % block_size)
        throw std::invalid_argument("invalid thread or tile count");
    detail::validate(model);
    impl_ = std::make_unique<Impl>(model, cfg);
}

Session::~Session() = default;
Backend Session::backend() const noexcept { return impl_->backend; }
std::size_t Session::position() const noexcept { return impl_->pos; }

void Session::rewind(std::size_t position) {
    if (position > impl_->pos) throw std::out_of_range("cannot rewind forward");
    impl_->pos = position;
}

void Session::prefill(std::span<const std::uint32_t> tokens) {
    if (tokens.size() > impl_->s.context - impl_->pos) throw std::length_error("prefill too long");
    for (auto id : tokens)
        if (id >= impl_->s.vocabulary) throw std::out_of_range("token outside vocabulary");
    for (auto id : tokens) impl_->consume(id);
}

Prediction Session::step(std::uint32_t input, Selection sel) {
    impl_->check_input(input, 1, sel);
    return impl_->predict(input, sel);
}

Draft Session::draft(std::uint32_t seed, std::size_t steps, float min_confidence, Selection sel) {
    if (steps < 2 || steps > max_steps || !(min_confidence >= 0 && min_confidence <= 1))
        throw std::invalid_argument("invalid draft length or confidence");
    impl_->check_input(seed, steps, sel);
    Draft result;
    while (result.count < steps) {
        auto& prediction = result.steps[result.count++];
        prediction = impl_->predict(seed, sel);
        if (prediction.confidence < min_confidence) {
            result.stopped = true;
            break;
        }
        seed = prediction.best[0].token;
    }
    return result;
}

} // namespace vnni_draft
