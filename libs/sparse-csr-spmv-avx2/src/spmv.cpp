// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

#if defined(SPARSE_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace sparse {
namespace {

bool detect_avx2() noexcept {
#if !defined(SPARSE_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int needed = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((regs[2] & needed) != needed || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    // Compiler runtime checks CPUID and OS support for saving XMM/YMM state.
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

bool use_avx2(Backend backend) {
    switch (backend) {
    case Backend::Auto: return avx2_available();
    case Backend::Scalar: return false;
    case Backend::AVX2:
        if (!avx2_available()) throw std::runtime_error("AVX2 with FMA is unavailable");
        return true;
    }
    throw std::invalid_argument("Unknown backend");
}

template<std::size_t Block>
void check_shapes(const CompressedRows<Block>& a, std::size_t m,
                  std::span<const float> x, std::span<float> y) {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    if (m == 0 || m > 8 || a.rows() > limit / m || a.cols() > limit / m ||
        x.size() != m * a.cols() || y.size() != m * a.rows()) {
        throw std::invalid_argument("Expected 1..8 vectors with matching dimensions");
    }
}

void scale(std::span<float> y, float beta) noexcept {
    if (beta == 0) {
        std::fill(y.begin(), y.end(), 0.0f);
    } else if (beta != 1) {
        for (auto& v : y) v *= beta;
    }
}

void csr_scalar(const Csr& a, const float* x, float* y, float alpha, float beta) noexcept {
    const auto ptr = a.row_ptr();
    const auto idx = a.col_idx();
    const auto val = a.values();
    for (std::size_t r = 0; r < a.rows(); ++r) {
        auto p = ptr[r];
        const auto end = ptr[r + 1];
        // Match the AVX2 lanes and reduction tree, then append the short tail.
        float s[8]{};
        for (; end - p >= 8; p += 8) {
            for (std::size_t k = 0; k < 8; ++k) {
                s[k] = std::fma(val[p + k], x[idx[p + k]], s[k]);
            }
        }
        float dot = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
        for (; p < end; ++p) dot = std::fma(val[p], x[idx[p]], dot);
        y[r] = detail::combine(dot, alpha, beta, y + r);
    }
}

void bsr_scalar(const Bsr4x4& a, std::size_t m, const float* x, float* y,
                float alpha, float beta) noexcept {
    for (std::size_t r = 0; r < a.rows(); r += 4) {
        for (std::size_t b = 0; b < m; ++b) {
            float sums[4][4]{};
            for (auto p = a.row_ptr()[r / 4]; p < a.row_ptr()[r / 4 + 1]; ++p) {
                const auto c = 4 * static_cast<std::size_t>(a.col_idx()[p]);
                const auto* block = a.values().data() + 16 * p;
                for (std::size_t j = 0; j < 4; ++j) {
                    const float v = c + j < a.cols() ? x[b * a.cols() + c + j] : 0.0f;
                    for (std::size_t i = 0; i < 4; ++i) {
                        sums[i][j] = std::fma(block[4 * i + j], v, sums[i][j]);
                    }
                }
            }
            for (std::size_t i = 0; i < 4 && r + i < a.rows(); ++i) {
                const auto* s = sums[i];
                const float dot = (s[0] + s[1]) + (s[2] + s[3]);
                auto* out = y + b * a.rows() + r + i;
                *out = detail::combine(dot, alpha, beta, out);
            }
        }
    }
}

} // namespace

bool avx2_available() noexcept {
    static const bool available = detect_avx2();
    return available;
}

void spmv_csr_f32(const Csr& a, std::span<const float> x, std::span<float> y,
                  float alpha, float beta, Backend backend) {
    check_shapes(a, 1, x, y);
    [[maybe_unused]] const bool simd = use_avx2(backend);
    if (alpha == 0) return scale(y, beta);
#ifdef SPARSE_HAS_AVX2
    if (simd) return detail::csr_avx2(a, x.data(), y.data(), alpha, beta);
#endif
    csr_scalar(a, x.data(), y.data(), alpha, beta);
}

void spmv_bsr4x4_f32(const Bsr4x4& a, std::span<const float> x, std::span<float> y,
                     float alpha, float beta, Backend backend) {
    spmm_bsr4x4_f32(a, 1, x, y, alpha, beta, backend);
}

void spmm_bsr4x4_f32(const Bsr4x4& a, std::size_t m, std::span<const float> x,
                     std::span<float> y, float alpha, float beta, Backend backend) {
    check_shapes(a, m, x, y);
    [[maybe_unused]] const bool simd = use_avx2(backend);
    if (alpha == 0) return scale(y, beta);
#ifdef SPARSE_HAS_AVX2
    if (simd) return detail::bsr_avx2(a, m, x.data(), y.data(), alpha, beta);
#endif
    bsr_scalar(a, m, x.data(), y.data(), alpha, beta);
}

} // namespace sparse
