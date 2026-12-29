#include "simd.hpp"

namespace vnni_draft::detail {
float vnni_dot(const Mxfp4* w, const Q8* x, std::size_t count) noexcept {
    return simd_dot(w, x, count, [](__m256i a, __m256i b) {
        return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), a, b);
    });
}
} // namespace vnni_draft::detail
