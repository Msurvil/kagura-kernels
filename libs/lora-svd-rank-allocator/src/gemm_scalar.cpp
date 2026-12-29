#include "lora_svd/lora_svd.hpp"

namespace lora_svd {

Matrix gemm_scalar_impl(const Matrix& a, const Matrix& b) {
    Matrix c(a.rows(), b.cols(), 0.0);
    constexpr std::size_t block = 32;
    for (std::size_t ii = 0; ii < a.rows(); ii += block) {
        for (std::size_t kk = 0; kk < a.cols(); kk += block) {
            for (std::size_t jj = 0; jj < b.cols(); jj += block) {
                const std::size_t i_end = (ii + block < a.rows()) ? ii + block : a.rows();
                const std::size_t k_end = (kk + block < a.cols()) ? kk + block : a.cols();
                const std::size_t j_end = (jj + block < b.cols()) ? jj + block : b.cols();
                for (std::size_t i = ii; i < i_end; ++i) {
                    for (std::size_t k = kk; k < k_end; ++k) {
                        const double aik = a(i, k);
                        for (std::size_t j = jj; j < j_end; ++j) c(i, j) += aik * b(k, j);
                    }
                }
            }
        }
    }
    return c;
}

Matrix gemm_transpose_a_scalar_impl(const Matrix& a, const Matrix& b) {
    Matrix c(a.cols(), b.cols(), 0.0);
    constexpr std::size_t block = 32;
    for (std::size_t ii = 0; ii < a.cols(); ii += block) {
        for (std::size_t kk = 0; kk < a.rows(); kk += block) {
            for (std::size_t jj = 0; jj < b.cols(); jj += block) {
                const std::size_t i_end = (ii + block < a.cols()) ? ii + block : a.cols();
                const std::size_t k_end = (kk + block < a.rows()) ? kk + block : a.rows();
                const std::size_t j_end = (jj + block < b.cols()) ? jj + block : b.cols();
                for (std::size_t i = ii; i < i_end; ++i) {
                    for (std::size_t k = kk; k < k_end; ++k) {
                        const double aik = a(k, i);
                        for (std::size_t j = jj; j < j_end; ++j) c(i, j) += aik * b(k, j);
                    }
                }
            }
        }
    }
    return c;
}

}  // namespace lora_svd
