#include "kernels.hpp"

#if LONGCTX_X86
#include <immintrin.h>

namespace longctx::detail {

#if !defined(_MSC_VER)
__attribute__((target("avx2,fma")))
#endif
void avx2_rows(const float* query, const float* rows, float* scores,
               std::size_t count, std::size_t width) noexcept {
    const std::size_t full = width - width % 8;
    for (std::size_t i = 0; i < count; ++i) {
        const float* row = rows + i * width;
        __m256 sum = _mm256_setzero_ps();
        for (std::size_t d = 0; d < full; d += 8) {
            sum = _mm256_fmadd_ps(_mm256_loadu_ps(query + d), _mm256_loadu_ps(row + d), sum);
        }
        // Keep unused lanes untouched, even for signed zero.
        if (full != width) {
            const __m256i mask = _mm256_cmpgt_epi32(
                _mm256_set1_epi32(static_cast<int>(width % 8)),
                _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            const __m256 tail = _mm256_fmadd_ps(_mm256_maskload_ps(query + full, mask),
                                               _mm256_maskload_ps(row + full, mask), sum);
            sum = _mm256_blendv_ps(sum, tail, _mm256_castsi256_ps(mask));
        }
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, sum);
        scores[i] = reduce(lanes);
    }
}

} // namespace longctx::detail
#endif
