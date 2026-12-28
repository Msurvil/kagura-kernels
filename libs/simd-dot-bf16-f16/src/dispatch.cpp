// SPDX-License-Identifier: MIT
#include "internal.hpp"

#ifdef SIMD_DOT_AVX2
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace simd_dot {
using detail::u16;
using std::size_t;

#ifdef SIMD_DOT_AVX2
namespace {
#ifndef _MSC_VER
__attribute__((target("xsave")))
#endif
std::uint64_t xcr0() noexcept {
    return _xgetbv(0);
}

bool detect_avx2() noexcept {
    constexpr unsigned required = (1u << 12) | (1u << 26) | (1u << 27)
                                | (1u << 28) | (1u << 29); // FMA, XSAVE, OSXSAVE, AVX, F16C
#ifdef _MSC_VER
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    const auto features = static_cast<unsigned>(regs[2]);
#else
    unsigned a, b, features, d;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid_count(1, 0, a, b, features, d);
#endif
    if ((features & required) != required || (xcr0() & 6u) != 6u) return false;
#ifdef _MSC_VER
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    __cpuid_count(7, 0, a, b, features, d);
    return (b & (1u << 5)) != 0;
#endif
}
} // namespace
#endif

Backend resolve_backend(Backend requested) noexcept {
#ifdef SIMD_DOT_AVX2
    if (requested == Backend::Scalar) return Backend::Scalar;
    static const bool supported = detect_avx2();
    if (supported) return Backend::AVX2;
#else
    (void)requested;
#endif
    return Backend::Scalar;
}

const detail::Kernels& detail::kernels(Backend requested) noexcept {
#ifdef SIMD_DOT_AVX2
    if (resolve_backend(requested) == Backend::AVX2) return avx2;
#else
    (void)requested;
#endif
    return scalar;
}

void fp32_to_bf16(const float* src, u16* dst, size_t n, Backend backend) noexcept {
    detail::kernels(backend).pack_bf(src, dst, n);
}
void fp32_to_fp16(const float* src, u16* dst, size_t n, Backend backend) noexcept {
    detail::kernels(backend).pack_fp(src, dst, n);
}
void bf16_to_fp32(const u16* src, float* dst, size_t n, Backend backend) noexcept {
    detail::kernels(backend).unpack_bf(src, dst, n);
}
void fp16_to_fp32(const u16* src, float* dst, size_t n, Backend backend) noexcept {
    detail::kernels(backend).unpack_fp(src, dst, n);
}

float dot_bf16_fp32(const u16* a, const float* b, size_t n, Backend backend) noexcept {
    return detail::kernels(backend).dot_bf32(a, b, n);
}
float dot_fp16_fp32(const u16* a, const float* b, size_t n, Backend backend) noexcept {
    return detail::kernels(backend).dot_fp32(a, b, n);
}
float dot_bf16_bf16(const u16* a, const u16* b, size_t n, Backend backend) noexcept {
    return detail::kernels(backend).dot_bf16(a, b, n);
}
float dot_fp16_fp16(const u16* a, const u16* b, size_t n, Backend backend) noexcept {
    return detail::kernels(backend).dot_fp16(a, b, n);
}

bool gemv_bf16_fp32(const u16* w, const float* x, float* y,
                    size_t rows, size_t cols, size_t m, Backend backend) noexcept {
    if (m == 0 || m > 8) return false;
    detail::kernels(backend).gemv_bf(w, x, y, rows, cols, m);
    return true;
}
bool gemv_fp16_fp32(const u16* w, const float* x, float* y,
                    size_t rows, size_t cols, size_t m, Backend backend) noexcept {
    if (m == 0 || m > 8) return false;
    detail::kernels(backend).gemv_fp(w, x, y, rows, cols, m);
    return true;
}

void softmax_fp32_inplace(float* x, size_t n, Backend backend) noexcept {
    detail::kernels(backend).normalize(x, x, n);
}
float logsumexp_fp32(const float* x, size_t n, Backend backend) noexcept {
    return detail::kernels(backend).normalize(x, nullptr, n);
}

} // namespace simd_dot
