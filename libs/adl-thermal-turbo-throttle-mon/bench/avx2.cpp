// SPDX-License-Identifier: MIT
#include "workload.hpp"

#include <immintrin.h>

namespace workload {

std::uint32_t avx2(const std::uint8_t* a, const std::int8_t* b, std::size_t n) noexcept {
    auto acc = _mm256_setzero_si256();
    while (n >= 16) {
        // Widen before multiplying. maddubs would saturate adjacent pairs.
        const auto x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
        const auto y = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b));
        const auto pairs = _mm256_madd_epi16(_mm256_cvtepu8_epi16(x), _mm256_cvtepi8_epi16(y));
        acc = _mm256_add_epi32(acc, pairs);
        a += 16;
        b += 16;
        n -= 16;
    }
    alignas(32) std::uint32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc);
    auto result = scalar(a, b, n);
    for (const auto lane : lanes) {
        result += lane;
    }
    return result;
}

} // namespace workload
