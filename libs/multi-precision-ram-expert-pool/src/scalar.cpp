// SPDX-License-Identifier: MIT
#include "kernels.hpp"
#include "grids.hpp"
#include <algorithm>
#include <cmath>

namespace mpram::detail {
namespace {

void quantize(const float* x, Q8* q) noexcept {
    float peak = 0;
    for (int j = 0; j < 32; ++j)
        peak = std::max(peak, std::abs(x[j]));
    q->scale = peak / 127.0f;
    const float factor = peak > 0 ? 127.0f / peak : 0;
    for (int j = 0; j < 32; ++j) {
        const float v = std::isfinite(factor) ? x[j] * factor : (x[j] / peak) * 127;
        q->values[j] = std::isfinite(v) ? static_cast<std::int8_t>(std::nearbyint(v)) : 0;
    }
}

float mx_dot(const Byte* w, const Q8* x, std::size_t n) noexcept {
    float sum = 0;
    for (; n; n -= 32, w += sizeof(MXFP4), ++x) {
        int dot = 0;
        for (int j = 0; j < 16; ++j) {
            dot += e2m1[w[1 + j] & 15] * x->values[j];
            dot += e2m1[w[1 + j] >> 4] * x->values[16 + j];
        }
        sum += dot * (mx_scale[w[0]] * x->scale);
    }
    return sum;
}

float iq2_dot(const Byte* w, const Q8* x, std::size_t n) noexcept {
    float sum = 0;
    for (; n; n -= 256, w += sizeof(IQ2_XXS)) {
        const float d = half(load16(w)) * 0.25f;
        for (int b = 0; b < 8; ++b, ++x) {
            const Byte* aux = w + 2 + 8*b;
            const auto meta = load32(aux + 4);
            int dot = 0;
            for (int i = 0; i < 4; ++i) {
                auto word = iq2xxs_grid[aux[i]];
                const auto& sign = signs.lanes[(meta >> (7*i)) & 127];
                for (int j = 0; j < 8; ++j, word >>= 8)
                    dot += int(word & 255) * sign[j] * x->values[8*i+j];
            }
            sum += dot * (d * (0.5f + (meta >> 28)) * x->scale);
        }
    }
    return sum;
}

float iq1_dot(const Byte* w, const Q8* x, std::size_t n) noexcept {
    float sum = 0;
    for (; n; n -= 256, w += sizeof(IQ1_S)) {
        const float d = half(load16(w));
        for (int b = 0; b < 8; ++b, ++x) {
            const unsigned h = load16(w + 34 + 2*b);
            const float delta = (h & 0x8000) ? -0.125f : 0.125f;
            const float scale = d * (2 * ((h >> 12) & 7) + 1);
            float dot = 0;
            for (int i = 0; i < 4; ++i) {
                const unsigned index = w[2 + 4*b + i] | (((h >> (3*i)) & 7) << 8);
                auto word = iq1s_grid[index];
                for (int j = 0; j < 8; ++j, word >>= 8) {
                    const auto lane = static_cast<std::int8_t>(word);
                    dot += (lane + delta) * x->values[8*i+j];
                }
            }
            sum += dot * (scale * x->scale);
        }
    }
    return sum;
}

} // namespace
const Kernels scalar{Backend::scalar, quantize, {mx_dot, iq2_dot, iq1_dot}};
} // namespace mpram::detail
