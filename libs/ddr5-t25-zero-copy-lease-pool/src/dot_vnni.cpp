// SPDX-License-Identifier: MIT
#include "dot_blocks.hpp"

namespace t25::detail {

std::int64_t dot_vnni(const std::uint8_t* a, const std::int8_t* w, std::size_t n) noexcept {
    return dot_blocks<32>(a, w, n, [](__m256i sum, const std::uint8_t* x, const std::int8_t* y) {
        const auto u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
        const auto s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y));
        return _mm256_dpbusd_avx_epi32(sum, u, s);
    });
}

} // namespace t25::detail
