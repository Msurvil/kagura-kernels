// SPDX-License-Identifier: MIT
#include "detail.h"

#include <algorithm>
#include <cmath>

namespace q8k::detail {
namespace {

void quantize(const float* src, BlockQ8K* dst, std::size_t blocks) noexcept {
    for (std::size_t k = 0; k < blocks; ++k, src += QK_K) {
        BlockQ8K& b = dst[k];
        float peak = 0;
        for (std::size_t j = 0; j < QK_K; ++j)
            if (std::isfinite(src[j])) peak = std::max(peak, std::abs(src[j]));
        if (peak == 0) {
            b = {};
            continue;
        }
        // Keep even the smallest scale nonzero and 127*d finite at FLT_MAX.
        b.d = std::max(peak / 127.f, std::numeric_limits<float>::denorm_min());
        if (static_cast<double>(b.d) * 127 > std::numeric_limits<float>::max())
            b.d = std::nextafter(b.d, 0.f);
        const bool tiny = b.d < std::numeric_limits<float>::min();
        const float inverse = tiny ? 0.f : 1.f / b.d;
        for (std::size_t g = 0; g < QK_K / 16; ++g) {
            int sum = 0;
            for (std::size_t j = 16 * g; j < 16 * (g + 1); ++j) {
                const float x = std::isfinite(src[j]) ? src[j] : 0.f;
                const float q = std::nearbyint(tiny ? x / b.d : x * inverse);
                b.qs[j] = static_cast<std::int8_t>(std::clamp(q, -127.f, 127.f));
                sum += b.qs[j];
            }
            b.bsums[g] = static_cast<std::int16_t>(sum);
        }
    }
}

std::int32_t integer(const BlockQ8K& a, const BlockQ8K& b) noexcept {
    std::int32_t sum = 0;
    for (std::size_t j = 0; j < QK_K; ++j) sum += a.qs[j] * b.qs[j];
    return sum;
}

float dot(const BlockQ8K* a, const BlockQ8K* b, std::size_t blocks) noexcept {
    float sum = 0;
    for (std::size_t k = 0; k < blocks; ++k)
        sum += static_cast<float>(integer(a[k], b[k])) * (a[k].d * b[k].d);
    return sum;
}

void gemm(MatrixViewQ8K weights, MatrixViewQ8K inputs, float* out, std::size_t stride) noexcept {
    for (std::size_t m = 0; m < inputs.rows; ++m)
        for (std::size_t n = 0; n < weights.rows; ++n)
            out[m * stride + n] = dot(weights.row(n), inputs.row(m), weights.cols / QK_K);
}

} // namespace

constinit const Kernels scalar{quantize, integer, dot, gemm};
} // namespace q8k::detail
