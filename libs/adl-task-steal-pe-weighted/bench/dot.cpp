// SPDX-License-Identifier: MIT
#include "dot.hpp"

#if defined(ADL_X86_SIMD)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace example {

#if defined(ADL_X86_SIMD)
std::int32_t avx2_dot(const std::uint8_t*, const std::int8_t*, std::size_t) noexcept;
std::int32_t vnni_dot(const std::uint8_t*, const std::int8_t*, std::size_t) noexcept;

namespace {
struct Registers {
    unsigned a, b, c, d;
};

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#ifdef _MSC_VER
    int regs[4];
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(regs[0]), static_cast<unsigned>(regs[1]),
            static_cast<unsigned>(regs[2]), static_cast<unsigned>(regs[3])};
#else
    Registers r;
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
    return r;
#endif
}

#ifndef _MSC_VER
__attribute__((target("xsave")))
#endif
bool ymm_enabled() noexcept {
    return (_xgetbv(0) & 6u) == 6u;
}
} // namespace
#endif

Kernels detect() noexcept {
    Kernels kernels;
#if defined(ADL_X86_SIMD)
    if (cpuid(0).a < 7) return kernels;
    constexpr unsigned required = (1u << 27) | (1u << 28) | (1u << 12); // OSXSAVE, AVX, FMA
    if ((cpuid(1).c & required) != required || !ymm_enabled()) return kernels;
    const auto leaf7 = cpuid(7);
    if (!(leaf7.b & (1u << 5))) return kernels;
    kernels.avx2 = avx2_dot;
    if (leaf7.a >= 1 && (cpuid(7, 1).a & (1u << 4))) kernels.vnni = vnni_dot;
#endif
    return kernels;
}

} // namespace example
