// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <algorithm>
#include <cmath>

namespace q80::detail {
namespace {

bool quantize(const float* src, std::size_t blocks, BlockQ8_0* dst) noexcept {
    for (std::size_t k = 0; k < blocks; ++k, src += QK8_0) {
        float peak = 0.0f;
        for (std::size_t i = 0; i < QK8_0; ++i) {
            const float a = std::abs(src[i]);
            if (!(a <= max_input)) return false;
            peak = std::max(peak, a);
        }
        const float inv = set_scale(dst[k], peak);
        for (std::size_t i = 0; i < QK8_0; ++i)
            dst[k].qs[i] = static_cast<std::int8_t>(std::round(src[i] * inv));
    }
    return true;
}

std::int32_t integer_dot(const BlockQ8_0& w, const BlockQ8_0& x) noexcept {
    std::int32_t sum = 0;
    for (std::size_t i = 0; i < QK8_0; ++i) sum += w.qs[i] * x.qs[i];
    return sum;
}

// Match the SIMD lane grouping and final reduction order exactly.
float dot(const BlockQ8_0* w, const BlockQ8_0* x, std::size_t blocks) noexcept {
    float acc[8]{};
    for (std::size_t k = 0; k < blocks; ++k) {
        const float scale = expand(w[k].d) * expand(x[k].d);
        for (std::size_t lane = 0; lane < 8; ++lane) {
            int sum = 0;
            for (std::size_t i = 4 * lane; i < 4 * lane + 4; ++i)
                sum += w[k].qs[i] * x[k].qs[i];
            acc[lane] += static_cast<float>(sum) * scale;
        }
    }
    for (int i = 0; i < 4; ++i) acc[i] += acc[i + 4];
    return (acc[0] + acc[2]) + (acc[1] + acc[3]);
}

void gemm(MatrixViewQ8_0 w, MatrixViewQ8_0 x, float* y, std::size_t ys) noexcept {
    for (std::size_t m = 0; m < x.rows; ++m)
        for (std::size_t r = 0; r < w.rows; ++r)
            y[m * ys + r] = dot(w.data + r * w.stride, x.data + m * x.stride, w.cols / QK8_0);
}

}  // namespace

constinit const Kernels scalar{quantize, integer_dot, dot, gemm};

}  // namespace q80::detail
