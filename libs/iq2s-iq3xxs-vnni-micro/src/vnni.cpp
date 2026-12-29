#include "simd.hpp"

namespace iq::detail {
namespace {

struct VnniDot {
    static __m256i apply(__m256i x, __m256i w) noexcept {
        return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), x, w);
    }
};

} // namespace

void vnni(const MatrixView& w, const BlockQ8K* x, float* y, unsigned m, RowMode mode) noexcept {
    run<Simd<VnniDot>>(w, x, y, m, mode);
}

} // namespace iq::detail
