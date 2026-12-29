// SPDX-License-Identifier: MIT
#include "internal.hpp"

namespace q3k::detail {

void scalar(MatrixView w, std::size_t m, const BlockQ8K* x, float* y) noexcept {
    const auto blocks = w.cols / QK_K;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.data.data() + r * w.stride_bytes;
        float sums[max_tokens]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto block = load_block(row + b * sizeof(BlockQ3K));
            const float d = from_half(block.d);
            int dots[max_tokens]{};
            for (std::size_t g = 0; g < 16; ++g) {
                const int s = scale(block, g);
                std::int8_t weights[16];
                for (std::size_t j = 0; j < 16; ++j) {
                    weights[j] = static_cast<std::int8_t>(code(block, g * 16 + j));
                }
                for (std::size_t t = 0; t < m; ++t) {
                    const auto* a = x[t * blocks + b].qs + 16 * g;
                    int partial = 0;
                    for (std::size_t j = 0; j < 16; ++j) partial += weights[j] * a[j];
                    dots[t] += s * partial;
                }
            }
            for (std::size_t t = 0; t < m; ++t) {
                sums[t] += static_cast<float>(dots[t]) * (d * x[t * blocks + b].d);
            }
        }
        for (std::size_t t = 0; t < m; ++t) y[t * w.rows + r] = sums[t];
    }
}

} // namespace q3k::detail
