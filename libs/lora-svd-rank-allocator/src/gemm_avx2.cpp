#include "lora_svd/lora_svd.hpp"

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace lora_svd {

Matrix gemm_avx2_impl(const Matrix& a, const Matrix& b) {
#if !defined(__x86_64__) && !defined(__i386__) && !defined(_M_X64) && !defined(_M_IX86)
    return gemm_scalar_impl(a, b);
#else
    Matrix c(a.rows(), b.cols(), 0.0);
    constexpr std::size_t block = 64;
    for (std::size_t ii = 0; ii < a.rows(); ii += block) {
        for (std::size_t kk = 0; kk < a.cols(); kk += block) {
            for (std::size_t jj = 0; jj < b.cols(); jj += block) {
                const std::size_t i_end = (ii + block < a.rows()) ? ii + block : a.rows();
                const std::size_t k_end = (kk + block < a.cols()) ? kk + block : a.cols();
                const std::size_t j_end = (jj + block < b.cols()) ? jj + block : b.cols();
                for (std::size_t i = ii; i < i_end; ++i) {
                    std::size_t j = jj;
                    for (; j + 4 <= j_end; j += 4) {
                        __m256d sum = _mm256_setzero_pd();
                        for (std::size_t k = kk; k < k_end; ++k) {
                            const __m256d av = _mm256_set1_pd(a(i, k));
                            const __m256d bv = _mm256_loadu_pd(b.data() + k * b.cols() + j);
                            sum = _mm256_fmadd_pd(av, bv, sum);
                        }
                        const __m256d old = _mm256_loadu_pd(c.data() + i * c.cols() + j);
                        _mm256_storeu_pd(c.data() + i * c.cols() + j, _mm256_add_pd(old, sum));
                    }
                    for (; j < j_end; ++j) {
                        double sum = 0.0;
                        for (std::size_t k = kk; k < k_end; ++k) sum += a(i, k) * b(k, j);
                        c(i, j) += sum;
                    }
                }
            }
        }
    }
    return c;
#endif
}

Matrix gemm_transpose_a_avx2_impl(const Matrix& a, const Matrix& b) {
#if !defined(__x86_64__) && !defined(__i386__) && !defined(_M_X64) && !defined(_M_IX86)
    return gemm_transpose_a_scalar_impl(a, b);
#else
    Matrix c(a.cols(), b.cols(), 0.0);
    constexpr std::size_t block = 64;
    for (std::size_t ii = 0; ii < a.cols(); ii += block) {
        for (std::size_t kk = 0; kk < a.rows(); kk += block) {
            for (std::size_t jj = 0; jj < b.cols(); jj += block) {
                const std::size_t i_end = (ii + block < a.cols()) ? ii + block : a.cols();
                const std::size_t k_end = (kk + block < a.rows()) ? kk + block : a.rows();
                const std::size_t j_end = (jj + block < b.cols()) ? jj + block : b.cols();
                for (std::size_t i = ii; i < i_end; ++i) {
                    std::size_t j = jj;
                    for (; j + 4 <= j_end; j += 4) {
                        __m256d sum = _mm256_setzero_pd();
                        for (std::size_t k = kk; k < k_end; ++k) {
                            const __m256d av = _mm256_set1_pd(a(k, i));
                            const __m256d bv = _mm256_loadu_pd(b.data() + k * b.cols() + j);
                            sum = _mm256_fmadd_pd(av, bv, sum);
                        }
                        const __m256d old = _mm256_loadu_pd(c.data() + i * c.cols() + j);
                        _mm256_storeu_pd(c.data() + i * c.cols() + j, _mm256_add_pd(old, sum));
                    }
                    for (; j < j_end; ++j) {
                        double sum = 0.0;
                        for (std::size_t k = kk; k < k_end; ++k) sum += a(k, i) * b(k, j);
                        c(i, j) += sum;
                    }
                }
            }
        }
    }
    return c;
#endif
}

}  // namespace lora_svd
