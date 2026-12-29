// SPDX-License-Identifier: MIT
#include "dot.hpp"

#include <immintrin.h>

namespace example {

std::int32_t avx2_dot(const std::uint8_t* a, const std::int8_t* b, std::size_t n) noexcept {
    auto acc = _mm256_setzero_si256();
    while (n >= 16) {
        // Widen before multiplication. maddubs would saturate extreme pairs.
        const auto x = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a)));
        const auto y = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(x, y));
        a += 16;
        b += 16;
        n -= 16;
    }
    std::uint32_t lanes[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), acc);
    auto sum = static_cast<std::uint32_t>(scalar(a, b, n));
    for (auto lane : lanes) sum += lane;
    return std::bit_cast<std::int32_t>(sum);
}

} // namespace example
