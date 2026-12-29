// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace kv_int8::detail {

// Maintain both the weighted vector and denominator relative to the largest
// score seen so far. Rescale prior work only on a new maximum.
template<class Ops, class Row>
void online(const float* q, const Row* keys, const Row* values,
            std::size_t count, float* out, float score_scale) noexcept {
    std::fill_n(out, Row::dim, 0.0f);
    float maximum = -std::numeric_limits<float>::infinity();
    float denom = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
        const float score = Ops::dot(q, keys[i]) * score_scale;
        float weight = 1.0f;
        if (score > maximum) {
            const float factor = std::exp(maximum - score);
            for (std::size_t j = 0; j < Row::dim; ++j) out[j] *= factor;
            denom *= factor;
            maximum = score;
        } else {
            weight = std::exp(score - maximum);
        }
        denom += weight;
        Ops::accum(out, weight, values[i]);
    }
    if (count != 0) {
        const float inv = 1.0f / denom;
        for (std::size_t j = 0; j < Row::dim; ++j) out[j] *= inv;
    }
}

} // namespace kv_int8::detail
