// SPDX-License-Identifier: MIT
#include "internal.hpp"

#if defined(Q3K_HAS_AVX2) || defined(Q3K_HAS_AVXVNNI)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif
#endif

namespace q3k {
namespace {

#if defined(Q3K_HAS_AVX2) || defined(Q3K_HAS_AVXVNNI)
struct Registers {
    unsigned a, b, c, d;
};

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int regs[4];
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(regs[0]), static_cast<unsigned>(regs[1]),
            static_cast<unsigned>(regs[2]), static_cast<unsigned>(regs[3])};
#else
    Registers regs;
    __cpuid_count(leaf, subleaf, regs.a, regs.b, regs.c, regs.d);
    return regs;
#endif
}

#if !defined(_MSC_VER)
__attribute__((target("xsave")))
#endif
bool ymm_enabled() noexcept {
    return (_xgetbv(0) & 6) == 6; // XMM and YMM state enabled by the OS
}
#endif

Backend detect() noexcept {
#if defined(Q3K_HAS_AVX2) || defined(Q3K_HAS_AVXVNNI)
    if (cpuid(0).a < 7) return Backend::Scalar;
    constexpr unsigned avx_osxsave = (1u << 28) | (1u << 27);
    if ((cpuid(1).c & avx_osxsave) != avx_osxsave || !ymm_enabled()) return Backend::Scalar;
    const auto features = cpuid(7);
    if (!(features.b & (1u << 5))) return Backend::Scalar;
#if defined(Q3K_HAS_AVXVNNI)
    if (features.a >= 1 && (cpuid(7, 1).a & (1u << 4))) return Backend::AVXVNNI;
#endif
#if defined(Q3K_HAS_AVX2)
    return Backend::AVX2;
#endif
#endif
    return Backend::Scalar;
}

} // namespace

Backend best_backend() noexcept {
    static const auto selected = detect();
    return selected;
}

detail::Kernel detail::resolve(Backend backend) noexcept {
    if (backend == Backend::Auto) backend = best_backend();
    switch (backend) {
    case Backend::Scalar: return scalar;
#if defined(Q3K_HAS_AVX2)
    case Backend::AVX2: return best_backend() != Backend::Scalar ? avx2 : nullptr;
#endif
#if defined(Q3K_HAS_AVXVNNI)
    case Backend::AVXVNNI: return best_backend() == Backend::AVXVNNI ? avxvnni : nullptr;
#endif
    default: return nullptr;
    }
}

bool backend_available(Backend backend) noexcept {
    return detail::resolve(backend) != nullptr;
}

} // namespace q3k
