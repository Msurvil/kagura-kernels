// SPDX-License-Identifier: MIT
#include "dot.hpp"

#include <immintrin.h>

namespace example {

std::int32_t vnni_dot(const std::uint8_t* a, const std::int8_t* b, std::size_t n) noexcept {
    auto acc = _mm256_setzero_si256();
    while (n >= 32) {
        const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
        const auto y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
        acc = _mm256_dpbusd_avx_epi32(acc, x, y);
        a += 32;
        b += 32;
        n -= 32;
    }
    std::uint32_t lanes[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), acc);
    auto sum = static_cast<std::uint32_t>(scalar(a, b, n));
    for (auto lane : lanes) sum += lane;
    return std::bit_cast<std::int32_t>(sum);
}

} // namespace example
