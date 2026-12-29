// SPDX-License-Identifier: MIT
#include "simd.hpp"

#include <bit>

namespace tq1::detail {
namespace {
struct AVX2 {
    static simd::Decoded decode(const BlockTQ1& w) noexcept { return simd::decode(w); }

    static int dot(const simd::Decoded& w, const std::int8_t* x) noexcept {
        auto pairs = _mm256_setzero_si256();
        int wraps = 0;
        for (int i = 0; i < 8; ++i) {
            const auto a = simd::load(x + 32 * i);
            const auto signed_a = _mm256_sign_epi8(a, w.lanes[i]);
            // With unit coefficients both MADDs are pairwise widening adds.
            // A 16-bit lane accumulates at most 16 signed bytes.
            pairs = _mm256_add_epi16(pairs, _mm256_maddubs_epi16(_mm256_set1_epi8(1), signed_a));
            // Negating -128 in a byte wraps. Only trit -1 has its sign bit
            // set, so each bit counted here restores exactly 256 to the dot.
            const auto min = _mm256_cmpeq_epi8(a, _mm256_set1_epi8(-128));
            const auto mask = _mm256_movemask_epi8(_mm256_and_si256(min, w.lanes[i]));
            wraps += std::popcount(static_cast<unsigned>(mask));
        }
        return simd::reduce(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1))) + (wraps << 8);
    }
};
}  // namespace

void avx2(const BlockTQ1* w, const BlockQ8* x, float* y, std::size_t m,
          std::size_t n, std::size_t blocks) noexcept {
    run<AVX2>(w, x, y, m, n, blocks);
}
}  // namespace tq1::detail
