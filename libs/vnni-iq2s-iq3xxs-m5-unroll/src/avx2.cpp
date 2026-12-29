#include "simd.hpp"

namespace vnni_iq::detail {
namespace {

struct Avx2 {
    static constexpr bool vnni = false;

    static __m256i add_pair(__m256i acc, __m256i x, __m256i a,
                            __m256i b, __m256i scale) noexcept {
        const auto p = _mm256_maddubs_epi16(x, a);
        const auto q = _mm256_maddubs_epi16(x, b);
        // Four products fit int16, even at 4 * 128 * 62 = 31744.
        const auto dots = _mm256_hadd_epi16(p, q);
        return _mm256_add_epi32(acc, _mm256_madd_epi16(dots, scale));
    }

    static __m256i add(__m256i acc, __m256i x, __m256i w, __m256i scale) noexcept {
        // Pair sums are bounded by 2 * 128 * 62, safely below saturation.
        const auto pairs = _mm256_maddubs_epi16(x, w);
        return _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, scale));
    }
};

} // namespace

template<class W>
void avx2(problem<W> p, options opts) noexcept {
    simd<Avx2>(p, opts);
}

template void avx2(problem<iq2_s>, options) noexcept;
template void avx2(problem<iq3_xxs>, options) noexcept;

} // namespace vnni_iq::detail
