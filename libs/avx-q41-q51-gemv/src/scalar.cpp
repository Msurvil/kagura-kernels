// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>

namespace qgemv::detail {

void quantize_scalar(const float* src, BlockQ8_1* dst, std::size_t blocks) noexcept {
    for (std::size_t b = 0; b < blocks; ++b, src += QK) {
        float peak = 0;
        for (std::size_t i = 0; i < QK; ++i) peak = std::max(peak, std::abs(src[i]));
        const float d = peak / 127.0f;
        if (d == 0) {
            dst[b] = {};
            continue;
        }
        // Normalize before multiplying for tiny values whose reciprocal overflows.
        const bool tiny = peak < 128.0f * std::numeric_limits<float>::min();
        const float inv = tiny ? 0.0f : 127.0f / peak;
        int sum = 0;
        for (std::size_t i = 0; i < QK; ++i) {
            const float scaled = tiny ? (src[i] / peak) * 127.0f : src[i] * inv;
            const auto q = static_cast<std::int8_t>(std::nearbyint(scaled));
            dst[b].qs[i] = q;
            sum += q;
        }
        dst[b].d = d;
        dst[b].s = d * static_cast<float>(sum);
    }
}

template<class Weight>
static void multiply(const Weight* w, const BlockQ8_1* x, float* y, std::size_t n,
                     std::size_t blocks, std::size_t m) noexcept {
    for (std::size_t row = 0; row < m; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
            float acc = 0;
            for (std::size_t b = 0; b < blocks; ++b) {
                const auto& a = x[row * blocks + b];
                const auto& v = w[col * blocks + b];
                int dot = 0;
                for (std::size_t i = 0; i < QK; ++i) dot += code(v, i) * a.qs[i];
                const float d = half_to_float(v.d) * a.d;
                acc += std::fma(d, static_cast<float>(dot), half_to_float(v.m) * a.s);
            }
            y[row * n + col] = acc;
        }
    }
}

const Kernels scalar{Backend::Scalar, quantize_scalar, multiply<BlockQ4_1>, multiply<BlockQ5_1>};

}  // namespace qgemv::detail
