#include "pe_tile/gemv.hpp"

#include <immintrin.h>

namespace pe_tile {
namespace {

float reduce(__m256 lanes) noexcept {
    const __m128 pairs = _mm_add_ps(_mm256_castps256_ps128(lanes),
                                    _mm256_extractf128_ps(lanes, 1));
    const __m128 sums = _mm_add_ps(pairs, _mm_movehl_ps(pairs, pairs));
    return _mm_cvtss_f32(_mm_add_ss(sums, _mm_shuffle_ps(sums, sums, _MM_SHUFFLE(1, 1, 1, 1))));
}

// Share each vector load from x across independent dot products.
template<int Rows>
void dots(const float* a, const float* x, float* y, std::size_t cols) noexcept {
    __m256 acc[Rows]{};
    const std::size_t vector_end = cols - cols % 8;
    for (std::size_t j = 0; j < vector_end; j += 8) {
        const __m256 v = _mm256_loadu_ps(x + j);
        for (int i = 0; i < Rows; ++i) {
            acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(a + i * cols + j), v, acc[i]);
        }
    }
    for (int i = 0; i < Rows; ++i) {
        float sum = reduce(acc[i]);
        for (std::size_t j = vector_end; j < cols; ++j) {
            sum += a[i * cols + j] * x[j];
        }
        y[i] = sum;
    }
}

} // namespace

void gemv_avx2(const float* a, const float* x, float* y,
               std::size_t rows, std::size_t cols) noexcept {
    if (cols == 0) {
        gemv_scalar(a, x, y, rows, cols);
        return;
    }
    std::size_t i = 0;
    for (; rows - i >= 4; i += 4) {
        dots<4>(a + i * cols, x, y + i, cols);
    }
    for (; i < rows; ++i) {
        dots<1>(a + i * cols, x, y + i, cols);
    }
}

} // namespace pe_tile
