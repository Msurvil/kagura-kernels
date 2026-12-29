#include "simd.hpp"

namespace iq::detail {
namespace {

struct Avx2Dot {
    static __m256i apply(__m256i x, __m256i w) noexcept {
        // Pair sums are bounded by 2 * 128 * 62, below signed saturation.
        const auto pairs = _mm256_maddubs_epi16(x, w);
        return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    }
};

} // namespace

void avx2(const MatrixView& w, const BlockQ8K* x, float* y, unsigned m, RowMode mode) noexcept {
    run<Simd<Avx2Dot>>(w, x, y, m, mode);
}

} // namespace iq::detail
