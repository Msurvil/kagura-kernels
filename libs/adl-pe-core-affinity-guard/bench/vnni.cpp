// SPDX-License-Identifier: MIT
#include "workload.hpp"
#include <immintrin.h>

namespace load {

std::int32_t vnni(const bytes& x, const weights& w) noexcept {
    static_assert(length % 32 == 0);
    auto accum = _mm256_setzero_si256();
    for (std::size_t i = 0; i < length; i += 32) {
        const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.data() + i));
        const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.data() + i));
        accum = _mm256_dpbusd_avx_epi32(accum, a, b);
    }
    std::int32_t lanes[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), accum);
    std::int32_t sum = 0;
    for (auto lane : lanes) sum += lane;
    return sum;
}

} // namespace load
