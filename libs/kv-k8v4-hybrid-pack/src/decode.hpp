// SPDX-License-Identifier: MIT
#pragma once

#include <k8v4/k8v4.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace k8v4::detail {

// Specialize once per kernel pair so dispatch stays outside the sequence loop.
template<auto Dot, auto Accum, class Key, class Value>
void decode(const float* q, const Key* keys, const Value* values, float* out,
            std::size_t blocks, std::size_t tokens) noexcept {
    const std::size_t dim = blocks * block_size;
    std::fill_n(out, dim, 0.0f);
    if (tokens == 0) return;

    const float inv_sqrt_dim = 1.0f / std::sqrt(static_cast<float>(dim));
    float peak = -std::numeric_limits<float>::infinity();
    float sum = 0.0f;
    for (std::size_t t = 0; t < tokens; ++t) {
        const float score = Dot(q, keys + t * blocks, blocks) * inv_sqrt_dim;
        float weight = 1.0f;
        if (score > peak) {
            // Both the denominator and the partial output refer to the old peak.
            if (t != 0) {
                const float factor = std::exp(peak - score);
                sum *= factor;
                for (std::size_t j = 0; j < dim; ++j) out[j] *= factor;
            }
            peak = score;
        } else if (score < peak) {
            weight = std::exp(score - peak);
        }
        sum += weight;
        Accum(values + t * blocks, weight, out, blocks);
    }
    const float norm = 1.0f / sum;
    for (std::size_t j = 0; j < dim; ++j) out[j] *= norm;
}

}  // namespace k8v4::detail
