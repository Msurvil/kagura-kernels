#include "lora_svd/lora_svd.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace {
std::size_t checked_product(std::size_t rows, std::size_t cols) {
    if (rows != 0 && cols > static_cast<std::size_t>(-1) / rows) {
        throw std::overflow_error("matrix dimensions overflow");
    }
    return rows * cols;
}
}

namespace lora_svd {

Matrix::Matrix(std::size_t rows, std::size_t cols, double value)
    : rows_(rows), cols_(cols), values_(checked_product(rows, cols), value) {}

void Matrix::fill(double value) { std::fill(values_.begin(), values_.end(), value); }

Matrix gemm_scalar_impl(const Matrix& a, const Matrix& b);
Matrix gemm_transpose_a_scalar_impl(const Matrix& a, const Matrix& b);
Matrix gemm_avx2_impl(const Matrix& a, const Matrix& b);
Matrix gemm_transpose_a_avx2_impl(const Matrix& a, const Matrix& b);

bool cpu_supports_avx2_fma() noexcept {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, 0, 0);
    if (regs[0] < 1) return false;
    __cpuidex(regs, 1, 0);
    const bool osxsave = (regs[2] & (1 << 27)) != 0;
    const bool avx = (regs[2] & (1 << 28)) != 0;
    const bool fma = (regs[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !fma) return false;
    unsigned __int64 xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6) != 0x6) return false;
    __cpuidex(regs, 0, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
#else
    return false;
#endif
}

Matrix gemm(const Matrix& a, const Matrix& b, GemmBackend backend) {
    if (a.cols() != b.rows()) throw std::invalid_argument("gemm dimension mismatch");
    if (backend == GemmBackend::Scalar || (backend == GemmBackend::Auto && !cpu_supports_avx2_fma())) {
        return gemm_scalar_impl(a, b);
    }
    if (backend == GemmBackend::AVX2 && !cpu_supports_avx2_fma()) {
        throw std::runtime_error("AVX2 backend requested on a CPU without AVX2 and FMA");
    }
    return gemm_avx2_impl(a, b);
}

Matrix gemm_transpose_a(const Matrix& a, const Matrix& b, GemmBackend backend) {
    if (a.rows() != b.rows()) throw std::invalid_argument("transpose-gemm dimension mismatch");
    if (backend == GemmBackend::Scalar || (backend == GemmBackend::Auto && !cpu_supports_avx2_fma())) {
        return gemm_transpose_a_scalar_impl(a, b);
    }
    if (backend == GemmBackend::AVX2 && !cpu_supports_avx2_fma()) {
        throw std::runtime_error("AVX2 backend requested on a CPU without AVX2 and FMA");
    }
    return gemm_transpose_a_avx2_impl(a, b);
}

}  // namespace lora_svd
