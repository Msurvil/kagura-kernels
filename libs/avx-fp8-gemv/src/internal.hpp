// SPDX-License-Identifier: MIT
#pragma once
#include "avx_fp8_gemv.hpp"

#include <bit>
#include <limits>

namespace avx_fp8::detail {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

struct DecodeTable {
    float values[256]{};

    constexpr DecodeTable() {
        for (unsigned i = 0; i < 256; ++i) {
            const unsigned mag = i & 127u;
            const float value = mag == 127 ? std::numeric_limits<float>::quiet_NaN()
                : mag < 8 ? static_cast<float>(mag) / 512.0f
                : std::bit_cast<float>((mag + (120u << 3)) << 20);
            values[i] = (i & 128u) ? -value : value;
        }
    }
};

inline constexpr DecodeTable lut{};

constexpr std::size_t ceil_div(std::size_t n, std::size_t d) noexcept {
    return n / d + (n % d != 0);
}

#ifdef AVX_FP8_X86
void decode_avx2(const std::uint8_t* codes, float* values, std::size_t count) noexcept;
void gemv_avx2(const MatrixViewFP8& w, const float* x, float* y, std::size_t m) noexcept;
#endif

} // namespace avx_fp8::detail
