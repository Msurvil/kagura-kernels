// SPDX-License-Identifier: MIT
#include "detail.hpp"

namespace avx_q4k_moe::detail {

void scalar(MatrixView weights, std::size_t rows, std::size_t blocks, std::size_t m,
            const BlockQ8K* input, float* output) noexcept {
    for (std::size_t r = 0; r < rows; ++r) {
        float sums[max_tokens]{};
        for (std::size_t k = 0; k < blocks; ++k) {
            const auto& w = weights.data[r * weights.row_stride + k];
            const auto fields = decode(w);
            const float d = from_half(w.d), dm = from_half(w.dmin);
            for (std::size_t t = 0; t < m; ++t) {
                const auto& x = input[t * blocks + k];
                int dot = 0, correction = 0;
                for (int g = 0; g < 8; ++g) {
                    int partial = 0;
                    for (int j = 0; j < 32; ++j) {
                        const int q = (w.qs[32 * (g / 2) + j] >> (4 * (g % 2))) & 15;
                        partial += q * x.qs[32 * g + j];
                    }
                    dot += fields.scales[g] * partial;
                    correction += fields.mins[g] * (x.bsums[2 * g] + x.bsums[2 * g + 1]);
                }
                sums[t] += x.d * (d * static_cast<float>(dot) - dm * static_cast<float>(correction));
            }
        }
        for (std::size_t t = 0; t < m; ++t) output[t * rows + r] = sums[t];
    }
}

} // namespace avx_q4k_moe::detail
