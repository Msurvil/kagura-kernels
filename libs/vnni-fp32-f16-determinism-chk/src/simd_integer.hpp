#pragma once

#include <immintrin.h>
#include <cstdint>

namespace parity::detail {
inline std::int32_t horizontal_sum(__m256i lanes) noexcept {
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(lanes), _mm256_extracti128_si256(lanes, 1));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum, _mm_srli_si128(sum, 4)));
}
} // namespace parity::detail
