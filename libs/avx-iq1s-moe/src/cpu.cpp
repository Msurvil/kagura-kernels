// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#include "iq1s_moe/moe.hpp"

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace iq1s_moe {
namespace {

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
void cpuid(unsigned int leaf, unsigned int subleaf, unsigned int &eax,
           unsigned int &ebx, unsigned int &ecx, unsigned int &edx) noexcept {
#if defined(_MSC_VER)
    int regs[4]{};
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    eax = static_cast<unsigned int>(regs[0]);
    ebx = static_cast<unsigned int>(regs[1]);
    ecx = static_cast<unsigned int>(regs[2]);
    edx = static_cast<unsigned int>(regs[3]);
#else
    __cpuid_count(leaf, subleaf, eax, ebx, ecx, edx);
#endif
}

[[nodiscard]] bool os_supports_ymm() noexcept {
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    cpuid(1U, 0U, eax, ebx, ecx, edx);
    if ((ecx & (1U << 27U)) == 0U || (ecx & (1U << 28U)) == 0U) {
        return false;
    }
    return (_xgetbv(0) & 0x6U) == 0x6U;
}
#endif

} // namespace

bool cpu_has_avx2_fma() noexcept {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    if (!os_supports_ymm()) {
        return false;
    }
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    cpuid(0U, 0U, eax, ebx, ecx, edx);
    if (eax < 7U) return false;
    cpuid(7U, 0U, eax, ebx, ecx, edx);
    const bool avx2 = (ebx & (1U << 5U)) != 0U;
    unsigned int one_eax = 0;
    unsigned int one_ebx = 0;
    unsigned int one_ecx = 0;
    unsigned int one_edx = 0;
    cpuid(1U, 0U, one_eax, one_ebx, one_ecx, one_edx);
    return avx2 && (one_ecx & (1U << 12U)) != 0U;
#else
    return false;
#endif
}

bool cpu_has_avx_vnni() noexcept {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    if (!cpu_has_avx2_fma()) {
        return false;
    }
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    // AVX-VNNI is advertised by CPUID.(EAX=07H, ECX=01H):EAX[4].
    cpuid(7U, 0U, eax, ebx, ecx, edx);
    if (eax < 1U) return false;
    cpuid(7U, 1U, eax, ebx, ecx, edx);
    return (eax & (1U << 4U)) != 0U;
#else
    return false;
#endif
}

SimdPath selected_simd_path() noexcept {
    static const SimdPath path = [] {
#if defined(IQ1S_HAVE_AVXVNNI)
        if (cpu_has_avx_vnni()) return SimdPath::AvxVnni;
#endif
        return cpu_has_avx2_fma() ? SimdPath::Avx2Fma : SimdPath::Scalar;
    }();
    return path;
}

bool simd_path_available(SimdPath path) noexcept {
    switch (path) {
    case SimdPath::Scalar: return true;
    case SimdPath::Avx2Fma: return selected_simd_path() != SimdPath::Scalar;
    case SimdPath::AvxVnni: return selected_simd_path() == SimdPath::AvxVnni;
    }
    return false;
}

} // namespace iq1s_moe
