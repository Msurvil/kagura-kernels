// SPDX-License-Identifier: MIT
#include "internal.hpp"

namespace iq2s::detail {

void scalar(const MatrixView& w, std::size_t tokens, const BlockQ8K* x, float* y) noexcept {
    const auto blocks = w.cols / QK_K;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.bytes.data() + r * w.stride();
        float sums[max_tokens]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto block = load_block(row + b * sizeof(BlockIQ2S));
            const float d = fp16_to_fp32(block.d) * 0.125f;
            int scaled[QK_K];
            for (unsigned g = 0; g < 32; ++g) {
                const auto word = magnitudes(block, g);
                const int scale = 2 * scale_code(block, g / 2) + 1;
                for (unsigned j = 0; j < 8; ++j) {
                    scaled[8 * g + j] = scale * weight(word, block.qs[32 + g], j);
                }
            }
            for (std::size_t m = 0; m < tokens; ++m) {
                const auto& q = x[m * blocks + b];
                int dot = 0;
                for (unsigned j = 0; j < QK_K; ++j) dot += scaled[j] * q.qs[j];
                sums[m] += static_cast<float>(dot) * (d * q.d);
            }
        }
        for (std::size_t m = 0; m < tokens; ++m) y[m * w.rows + r] = sums[m];
    }
}

} // namespace iq2s::detail
