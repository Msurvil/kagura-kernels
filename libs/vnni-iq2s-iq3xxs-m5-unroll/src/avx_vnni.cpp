#include "simd.hpp"

namespace vnni_iq::detail {
namespace {

struct AvxVnni {
    static constexpr bool vnni = true;

    static __m256i add_pair(__m256i acc, __m256i x, __m256i a,
                            __m256i b, __m256i scale) noexcept {
        const auto p = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), x, a);
        const auto q = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), x, b);
        return _mm256_dpwssd_avx_epi32(acc, _mm256_packs_epi32(p, q), scale);
    }

    static __m256i add(__m256i acc, __m256i x, __m256i w, __m256i scale) noexcept {
        // Four products fit signed int16 (4 * 128 * 62 = 31744).
        // VPDPWSSD multiplies that low half by the scale and ignores the high half.
        const auto dot = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), x, w);
        return _mm256_dpwssd_avx_epi32(acc, dot, scale);
    }
};

} // namespace

template<class W>
void avx_vnni(problem<W> p, options opts) noexcept {
    simd<AvxVnni>(p, opts);
}

template void avx_vnni(problem<iq2_s>, options) noexcept;
template void avx_vnni(problem<iq3_xxs>, options) noexcept;

} // namespace vnni_iq::detail
