#include <immintrin.h>
namespace kquant::detail {
namespace {
inline __m256i dot4(__m256i acc, __m256i weights, __m256i values) noexcept {
    // The largest pair magnitude is 2 * 63 * 128, below signed saturation.
    const auto pairs = _mm256_maddubs_epi16(weights, values);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
}
} // namespace
} // namespace kquant::detail
#define KQUANT_ENTRY avx2
#include "kernel.hpp"
