// SPDX-License-Identifier: MIT
#pragma once

#include "kernels.hpp"

#include <algorithm>
#include <bit>
#include <limits>

namespace mxfp4::detail {

static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);

inline float block_scale(float peak) noexcept {
    if (peak == 0.0f) return 0.0f;
    return std::max(peak / 127.0f, std::numeric_limits<float>::denorm_min());
}

template<auto Encode>
void quantize_batch(const float* input, std::size_t tokens, std::size_t width,
                    std::size_t stride, BlockQ8_32* dst) noexcept {
    const std::size_t whole = width - width % block_size;
    for (std::size_t t = 0; t < tokens; ++t) {
        const float* row = input + t * stride;
        for (std::size_t i = 0; i < whole; i += block_size)
            Encode(row + i, *dst++);
        if (whole < width) {
            float tail[block_size]{};
            std::copy_n(row + whole, width - whole, tail);
            Encode(tail, *dst++);
        }
    }
}

// The integer codebook stores twice the E2M1 value. Fold the 1/2 into the
// power of two, using double to keep even the smallest exponent normal.
constexpr double half_scale(std::uint8_t e) noexcept {
    if (e == 255) return std::numeric_limits<double>::quiet_NaN();
    return std::bit_cast<double>((std::uint64_t{1023 - 128} + e) << 52);
}

template<class Ops>
void apply_rows(const BlockQ8_32* cache, std::size_t tokens, std::size_t pitch,
                const BlockMXFP4* weights, std::size_t rows, float* output) noexcept {
    for (std::size_t r = 0; r < rows; ++r) {
        float sums[max_tokens]{};
        for (std::size_t b = 0; b < pitch; ++b) {
            const auto& w = weights[r * pitch + b];
            const auto codes = Ops::unpack(w);
            const double factor = half_scale(w.e8m0);
            for (std::size_t t = 0; t < tokens; ++t) {
                const auto& a = cache[t * pitch + b];
                const auto dot = Ops::dot(codes, a);
                // Round once per block and accumulate left-to-right in FP32.
                sums[t] += static_cast<float>((factor * a.scale) * dot);
            }
        }
        for (std::size_t t = 0; t < tokens; ++t)
            output[t * rows + r] = sums[t];
    }
}

}  // namespace mxfp4::detail
