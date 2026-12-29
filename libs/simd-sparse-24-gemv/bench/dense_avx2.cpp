// SPDX-License-Identifier: MIT
#include <cstddef>
#include <immintrin.h>

using std::size_t;

// The dense baseline also processes eight output rows per vector. Consume
// all four columns of each group, with one activation broadcast per column.
template<size_t M>
static void dense(size_t n, const float* w, const float* x, float* y) noexcept {
    constexpr size_t blocks = 8 / M;
    for (size_t row = 0; row < n; row += blocks * 8) {
        __m256 acc[blocks][M]{};
        for (size_t k = 0; k < n; ++k) {
            for (size_t b = 0; b < blocks; ++b) {
                const auto v = _mm256_loadu_ps(w + (row + b * 8) * n + k * 8);
                for (size_t j = 0; j < M; ++j) {
                    const auto a = _mm256_broadcast_ss(x + j * n + k);
                    acc[b][j] = _mm256_fmadd_ps(v, a, acc[b][j]);
                }
            }
        }
        for (size_t b = 0; b < blocks; ++b)
            for (size_t j = 0; j < M; ++j)
                _mm256_storeu_ps(y + j * n + row + b * 8, acc[b][j]);
    }
}

void dense_avx2(size_t n, size_t m, const float* w, const float* x, float* y) noexcept {
    switch (m) {
    case 1: dense<1>(n, w, x, y); break;
    case 4: dense<4>(n, w, x, y); break;
    case 8: dense<8>(n, w, x, y); break;
    }
}
