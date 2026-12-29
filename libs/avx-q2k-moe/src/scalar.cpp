// SPDX-License-Identifier: MIT
#include "internal.hpp"

namespace q2k::detail {

void scalar(const MatrixView& w, const BlockQ8K* x, std::size_t tokens, float* y) noexcept {
    const std::size_t blocks = w.cols / QK_K;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.data.data() + r * w.row_stride_bytes;
        float sums[max_tokens]{};
        for (std::size_t k = 0; k < blocks; ++k) {
            BlockQ2K b;
            std::memcpy(&b, row + k * sizeof(b), sizeof(b));
            const float d = from_half(b.d), dm = from_half(b.dmin);
            std::uint8_t scaled[QK_K];
            std::int16_t mins[16];
            for (std::size_t g = 0; g < 16; ++g) {
                const auto* bytes = b.qs + (g / 8) * 32 + (g % 2) * 16;
                const int shift = static_cast<int>(g & 6);
                const unsigned scale = b.scales[g] & 15u;
                mins[g] = b.scales[g] >> 4;
                // Apply one scale to eight bytes at once. Products are at
                // most 45, so the multiply cannot carry across bytes.
                for (std::size_t j = 0; j < 16; j += 8) {
                    std::uint64_t word;
                    std::memcpy(&word, bytes + j, sizeof(word));
                    word = ((word >> shift) & 0x0303030303030303ULL) * scale;
                    std::memcpy(scaled + g * 16 + j, &word, sizeof(word));
                }
            }
            for (std::size_t t = 0; t < tokens; ++t) {
                const auto& a = x[t * blocks + k];
                int dot = 0, offset = 0;
                for (std::size_t j = 0; j < QK_K; ++j) dot += scaled[j] * a.qs[j];
                for (std::size_t g = 0; g < 16; ++g) offset += mins[g] * a.sums[g];
                sums[t] += contribution(d, dm, dot, offset, a.d);
            }
        }
        for (std::size_t t = 0; t < tokens; ++t) y[t * w.rows + r] = sums[t];
    }
}

}  // namespace q2k::detail
