// SPDX-License-Identifier: MIT
#include "internal.hpp"
#include "tables.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace iq2xxs::detail {

void scalar_quantize(const float* x, BlockQ8* out, std::size_t groups) noexcept {
    for (std::size_t s = 0; s < groups; ++s, x += Q8_K) {
        float peak = 0;
        for (std::size_t j = 0; j < Q8_K; ++j) peak = std::max(peak, std::abs(x[j]));
        const float d = peak / 127.0f;
        if (d == 0) {
            out[s] = {};
            continue;
        }
        out[s].d = d;
        const bool tiny = d < std::numeric_limits<float>::min();
        const float inv = tiny ? 0.0f : 1.0f / d;
        for (std::size_t j = 0; j < Q8_K; ++j) {
            const float scaled = tiny ? x[j] / d : x[j] * inv;
            const float rounded = std::nearbyint(scaled);
            out[s].qs[j] = static_cast<std::int8_t>(std::min(127.0f, std::max(-127.0f, rounded)));
        }
    }
}

void scalar_gemv(MatrixView w, const BlockQ8* x, float* y, std::size_t m) noexcept {
    const auto blocks = w.cols / QK;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.weights.data() + r * w.stride_blocks;
        float sums[max_batch]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            const float d = half_to_float(row[b].d);
            for (unsigned s = 0; s < 8; ++s) {
                const auto* p = row[b].qs + 4 * s;
                const auto indices = word(p);
                const auto control = word(p + 2);
                const float db = subscale(d, control);
                std::int8_t decoded[32];
                for (unsigned g = 0; g < 4; ++g) {
                    auto values = grid[(indices >> (8 * g)) & 255];
                    auto signs = ksigns[(control >> (7 * g)) & 127];
                    for (unsigned j = 0; j < 8; ++j, values >>= 8, signs >>= 1) {
                        const int mag = static_cast<int>(values & 255);
                        decoded[8 * g + j] = static_cast<std::int8_t>(signs & 1 ? -mag : mag);
                    }
                }
                for (std::size_t t = 0; t < m; ++t) {
                    const BlockQ8& a = x[t * (w.cols / Q8_K) + 8 * b + s];
                    int dot = 0;
                    for (unsigned j = 0; j < 32; ++j) dot += decoded[j] * a.qs[j];
                    sums[t] += static_cast<float>(dot) * (db * a.d);
                }
            }
        }
        for (std::size_t t = 0; t < m; ++t) y[t * w.rows + r] = sums[t];
    }
}

} // namespace iq2xxs::detail
