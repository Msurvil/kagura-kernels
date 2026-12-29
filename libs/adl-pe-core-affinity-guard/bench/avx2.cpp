// SPDX-License-Identifier: MIT
#include "workload.hpp"
#include <immintrin.h>

namespace load {

std::int32_t avx2(const bytes& x, const weights& w) noexcept {
    static_assert(length % 16 == 0);
    auto accum = _mm256_setzero_si256();
    for (std::size_t i = 0; i < length; i += 16) {
        // Widen before multiplying so full-range inputs never saturate.
        const auto a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x.data() + i));
        const auto b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w.data() + i));
        const auto pairs = _mm256_madd_epi16(_mm256_cvtepu8_epi16(a), _mm256_cvtepi8_epi16(b));
        accum = _mm256_add_epi32(accum, pairs);
    }
    std::int32_t lanes[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), accum);
    std::int32_t sum = 0;
    for (auto lane : lanes) sum += lane;
    return sum;
}

} // namespace load
