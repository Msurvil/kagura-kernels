// SPDX-License-Identifier: MIT
#include "internal.hpp"

namespace iq3xxs {

bool gemv_reference(MatrixView w, std::size_t m, std::span<const float> x,
                    std::span<float> y) noexcept {
    if (!w.valid() || !m || m > max_batch || x.size() / m < w.cols || y.size() / m < w.rows)
        return false;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* ptr = detail::row_ptr(w, r);
        float sums[max_batch]{};
        for (std::size_t b = 0; b < w.cols / QK_K; ++b) {
            BlockIQ3XXS block;
            std::memcpy(&block, ptr + b * sizeof(block), sizeof(block));
            float weights[QK_K];
            dequantize_iq3xxs(block, weights);
            for (std::size_t t = 0; t < m; ++t) {
                const float* a = x.data() + t * w.cols + b * QK_K;
                for (std::size_t k = 0; k < QK_K; ++k)
                    sums[t] += a[k] * weights[k];
            }
        }
        for (std::size_t t = 0; t < m; ++t)
            y[t * w.rows + r] = sums[t];
    }
    return true;
}

void detail::scalar(MatrixView w, std::size_t m, const BlockQ8K* x, float* y) noexcept {
    const auto blocks = w.cols / QK_K;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = row_ptr(w, r);
        float sums[max_batch]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = row + b * sizeof(BlockIQ3XXS);
            const auto* qs = p + 2;
            int dots[max_batch]{};
            for (int s = 0; s < 8; ++s) {
                const auto word = read_word(qs + 64 + 4 * s);
                const int scale = 2 * static_cast<int>(word >> 28) + 1;
                std::int8_t weights[32];
                for (int j = 0; j < 8; ++j) {
                    const auto grid = iq3xxs_grid[qs[s * 8 + j]];
                    const auto mask = ksigns[(word >> (7 * (j / 2))) & 127u];
                    for (int k = 0; k < 4; ++k) {
                        const int val = magnitude(grid, k);
                        const bool neg = (mask >> (4 * (j % 2) + k)) & 1;
                        weights[4 * j + k] = static_cast<std::int8_t>(neg ? -val : val);
                    }
                }
                for (std::size_t t = 0; t < m; ++t) {
                    const auto* a = x[t * blocks + b].qs + 32 * s;
                    int dot = 0;
                    for (int k = 0; k < 32; ++k) dot += weights[k] * a[k];
                    dots[t] += dot * scale;
                }
            }
            const float d = quarter_scale(p);
            for (std::size_t t = 0; t < m; ++t)
                sums[t] += static_cast<float>(dots[t]) * (d * x[t * blocks + b].d);
        }
        for (std::size_t t = 0; t < m; ++t)
            y[t * w.rows + r] = sums[t];
    }
}

} // namespace iq3xxs
