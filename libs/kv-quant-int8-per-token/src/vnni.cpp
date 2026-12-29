// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <immintrin.h>

namespace kv_int8::detail {
int vnni_dot(const std::int8_t* q, const std::int8_t* k, std::size_t d) noexcept {
    // VPDPBUSD takes unsigned * signed. Bias q by 128, then remove
    // 128 * sum(k). This also handles -128 in either operand.
    const auto bias = _mm256_set1_epi8(-128);
    auto sum = _mm256_setzero_si256(), correction = sum;
    for (std::size_t i = 0; i < d; i += 32) {
        const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i));
        const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k + i));
        sum = _mm256_dpbusd_avx_epi32(sum, _mm256_xor_si256(a, bias), b);
        correction = _mm256_dpbusd_avx_epi32(correction, bias, b);
    }
    sum = _mm256_sub_epi32(sum, correction);
    auto x = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    x = _mm_add_epi32(x, _mm_srli_si128(x, 8));
    x = _mm_add_epi32(x, _mm_srli_si128(x, 4));
    return _mm_cvtsi128_si32(x);
}
} // namespace kv_int8::detail
