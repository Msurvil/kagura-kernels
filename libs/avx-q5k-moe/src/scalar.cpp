// SPDX-License-Identifier: MIT
#include "internal.hpp"

namespace q5k::detail {

void scalar(const MatrixView& w, std::size_t m, const BlockQ8K* input, float* output) noexcept {
    const auto blocks = w.cols / QK_K;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.data.data() + r * w.row_stride_bytes;
        float sums[max_tokens]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = row + b * sizeof(BlockQ5K);
            const auto block = load<BlockQ5K>(p);
            const auto f = factors(p);
            const float d = half(block.d);
            const float dm = half(block.dmin);
            int dots[max_tokens]{};
            int offsets[max_tokens]{};
            for (int g = 0; g < 8; ++g) {
                std::uint8_t codes[32];
                for (int j = 0; j < 32; ++j)
                    codes[j] = static_cast<std::uint8_t>(code(block, g, j));
                for (std::size_t t = 0; t < m; ++t) {
                    const auto& a = input[t * blocks + b];
                    int dot = 0;
                    for (int j = 0; j < 32; ++j)
                        dot += codes[j] * a.qs[g * 32 + j];
                    dots[t] += dot * f.scales[g];
                    offsets[t] += (a.bsums[2 * g] + a.bsums[2 * g + 1]) * f.mins[g];
                }
            }
            for (std::size_t t = 0; t < m; ++t) {
                const float dx = input[t * blocks + b].d;
                sums[t] += (d * dx) * static_cast<float>(dots[t]) -
                           (dm * dx) * static_cast<float>(offsets[t]);
            }
        }
        for (std::size_t t = 0; t < m; ++t)
            output[t * w.rows + r] = sums[t];
    }
}

}  // namespace q5k::detail
