#include "validation.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace draft_mla {

template<KVElement T>
Status attention_reference(const Config& c, std::span<const float> queries,
                           KVCache<T> cache, std::span<double> output) noexcept {
    const Status status = detail::validate(c, queries, cache, output);
    if (status != Status::ok) {
        return status;
    }

    std::array<double, max_window> weights;
    const double scale = 1.0 / std::sqrt(static_cast<double>(c.head_dim));
    const auto history = c.window - c.query_tokens;
    const auto block = c.block_size == 0 ? c.query_tokens : c.block_size;
    for (std::size_t t = 0; t < c.query_tokens; ++t) {
        for (std::size_t h = 0; h < c.num_q_heads; ++h) {
            const auto q_offset = (t * c.num_q_heads + h) * c.head_dim;
            const auto group = h / (c.num_q_heads / c.num_kv_heads);
            const auto offset = [&](std::size_t token) {
                const auto slot = (c.first + token) % c.capacity;
                return (group * c.capacity + slot) * c.head_dim;
            };

            double maximum = -std::numeric_limits<double>::infinity();
            std::size_t count = 0;
            for (std::size_t token = 0; token < c.window; ++token) {
                if (token >= history) {
                    const auto draft = token - history;
                    const bool visible = c.mask == Mask::causal ? draft <= t
                                                               : draft / block <= t / block;
                    if (!visible) {
                        break;
                    }
                }
                const auto k = offset(token);
                double dot = 0.0;
                for (std::size_t i = 0; i < c.head_dim; ++i) {
                    dot += static_cast<double>(queries[q_offset + i]) *
                           static_cast<double>(static_cast<float>(cache.keys[k + i]));
                }
                weights[count++] = dot * scale;
                maximum = std::max(maximum, dot * scale);
            }

            double denominator = 0.0;
            for (std::size_t token = 0; token < count; ++token) {
                weights[token] = std::exp(weights[token] - maximum);
                denominator += weights[token];
            }
            auto* result = output.data() + q_offset;
            std::fill_n(result, c.head_dim, 0.0);
            for (std::size_t token = 0; token < count; ++token) {
                const double probability = weights[token] / denominator;
                const auto v = offset(token);
                for (std::size_t i = 0; i < c.head_dim; ++i) {
                    result[i] += probability * static_cast<float>(cache.values[v + i]);
                }
            }
        }
    }
    return Status::ok;
}

template Status attention_reference(const Config&, std::span<const float>, KVCache<float>,
                                    std::span<double>) noexcept;
template Status attention_reference(const Config&, std::span<const float>, KVCache<BFloat16>,
                                    std::span<double>) noexcept;
template Status attention_reference(const Config&, std::span<const float>, KVCache<Float16>,
                                    std::span<double>) noexcept;

} // namespace draft_mla
