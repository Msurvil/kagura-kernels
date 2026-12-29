// SPDX-License-Identifier: MIT
#include "internal.hpp"

namespace iq3s {
Status gemv_reference(MatrixView w, std::span<const float> x, std::span<float> y) noexcept {
    if (!w.valid() || x.size() < w.cols || y.size() < w.rows) return Status::InvalidArgument;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.bytes.data() + r * w.stride_bytes;
        float sum = 0;
        for (std::size_t b = 0; b < w.cols / QK_K; ++b) {
            float decoded[QK_K];
            dequantize(detail::load<BlockIQ3S>(row + b * sizeof(BlockIQ3S)), decoded);
            for (std::size_t k = 0; k < QK_K; ++k) sum += decoded[k] * x[b * QK_K + k];
        }
        y[r] = sum;
    }
    return Status::Ok;
}

void detail::scalar(MatrixView w, const BlockQ8K* x, std::size_t m, float* y) noexcept {
    const std::size_t blocks = w.cols / QK_K;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.bytes.data() + r * w.stride_bytes;
        float sums[max_tokens]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto weights = load<BlockIQ3S>(row + b * sizeof(BlockIQ3S));
            int dots[max_tokens]{};
            for (int g = 0; g < 8; ++g) {
                std::int8_t v[32];
                unpack_group(weights, g, v);
                const int scale = multiplier(weights, g);
                for (std::size_t t = 0; t < m; ++t) {
                    const auto* q = x[t * blocks + b].qs + g * 32;
                    int dot = 0;
                    for (int j = 0; j < 32; ++j) dot += v[j] * q[j];
                    dots[t] += dot * scale;
                }
            }
            const float d = fp16_to_fp32(weights.d);
            for (std::size_t t = 0; t < m; ++t) {
                sums[t] += (d * x[t * blocks + b].d) * static_cast<float>(dots[t]);
            }
        }
        for (std::size_t t = 0; t < m; ++t) y[t * w.rows + r] = sums[t];
    }
}
} // namespace iq3s
