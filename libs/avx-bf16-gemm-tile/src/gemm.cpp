// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <cmath>
#include <memory>

#if defined(BF16_HAS_AVX2)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace avx_bf16 {
namespace {

using std::size_t;
using detail::bf16;

#if defined(BF16_HAS_AVX2)
#if !defined(_MSC_VER)
__attribute__((target("xsave")))
#endif
bool ymm_state_enabled() noexcept {
    return (_xgetbv(0) & 0x6u) == 0x6u; // OS saves both XMM and YMM state.
}

bool detect_avx2() noexcept {
    constexpr unsigned required = (1u << 12) | (1u << 27) | (1u << 28); // FMA, OSXSAVE, AVX
#if defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    if ((static_cast<unsigned>(regs[2]) & required) != required || !ymm_state_enabled())
        return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    unsigned eax, ebx, ecx, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx) ||
        (ecx & required) != required || !ymm_state_enabled())
        return false;
    return __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) && (ebx & (1u << 5));
#endif
}
#endif

// All dimensions here are nonzero. Reject byte extents that would overflow.
template<class T>
bool valid_matrix(const T* ptr, size_t rows, size_t cols, size_t stride) noexcept {
    constexpr size_t limit = std::numeric_limits<size_t>::max() / sizeof(T);
    return ptr && stride >= cols && cols <= limit && rows - 1 <= (limit - cols) / stride;
}

void scalar_gemm(const detail::Problem& g) noexcept {
    const size_t ai = g.trans_a ? 1 : g.lda, ap = g.trans_a ? g.lda : 1;
    const size_t bp = g.trans_b ? 1 : g.ldb, bj = g.trans_b ? g.ldb : 1;
    for (size_t i = 0; i < g.m; ++i) {
        for (size_t j = 0; j < g.n; ++j) {
            float sum = 0;
            for (size_t p = 0; p < g.k; ++p) {
                sum = std::fma(detail::expand(g.a[i * ai + p * ap]),
                               detail::expand(g.b[p * bp + j * bj]), sum);
            }
            float& c = g.c[i * g.ldc + j];
            c = g.beta == 0 ? g.alpha * sum : std::fma(g.alpha, sum, g.beta * c);
        }
    }
}

} // namespace

bool avx2_available() noexcept {
#if defined(BF16_HAS_AVX2)
    static const bool available = detect_avx2();
    return available;
#else
    return false;
#endif
}

size_t gemm_bf16_scratch_bytes() noexcept {
    return detail::panel_bytes + detail::alignment - 1;
}

Status gemm_bf16(size_t m, size_t n, size_t k, float alpha, const bf16* a, size_t lda,
                 const bf16* b, size_t ldb, float beta, float* c, size_t ldc,
                 void* scratch, size_t scratch_bytes, bool trans_a, bool trans_b,
                 Backend backend) noexcept {
    if (m == 0 || n == 0) return Status::Success;
    if (!valid_matrix(c, m, n, ldc)) return Status::InvalidArgument;
    if (backend != Backend::Auto && backend != Backend::Scalar && backend != Backend::AVX2)
        return Status::InvalidArgument;

    if (alpha == 0 || k == 0) {
        if (beta != 1) {
            for (size_t i = 0; i < m; ++i)
                for (size_t j = 0; j < n; ++j)
                    c[i * ldc + j] = beta == 0 ? 0.0f : beta * c[i * ldc + j];
        }
        return Status::Success;
    }

    if (!valid_matrix(a, trans_a ? k : m, trans_a ? m : k, lda) ||
        !valid_matrix(b, trans_b ? n : k, trans_b ? k : n, ldb))
        return Status::InvalidArgument;

    const detail::Problem g{m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, trans_a, trans_b};
    if (backend == Backend::Scalar || (backend == Backend::Auto && !avx2_available())) {
        scalar_gemm(g);
        return Status::Success;
    }
#if defined(BF16_HAS_AVX2)
    if (avx2_available()) {
        if (!scratch || scratch_bytes < gemm_bf16_scratch_bytes())
            return Status::InsufficientScratch;
        void* panels = std::align(detail::alignment, detail::panel_bytes, scratch, scratch_bytes);
        detail::blocked_gemm(g, panels);
        return Status::Success;
    }
#else
    (void)scratch;
    (void)scratch_bytes;
#endif
    return Status::UnsupportedBackend;
}

} // namespace avx_bf16
