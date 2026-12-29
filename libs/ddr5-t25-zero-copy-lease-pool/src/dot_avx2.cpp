// SPDX-License-Identifier: MIT
#include "dot_blocks.hpp"

namespace t25::detail {

std::int64_t dot_avx2(const std::uint8_t* a, const std::int8_t* w, std::size_t n) noexcept {
    return dot_blocks<16>(a, w, n, [](__m256i sum, const std::uint8_t* x, const std::int8_t* y) {
        // Widen first. maddubs would saturate pairs of full-range products.
        const auto u = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x)));
        const auto s = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y)));
        return _mm256_add_epi32(sum, _mm256_madd_epi16(u, s));
    });
}

} // namespace t25::detail
