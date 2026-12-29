// SPDX-License-Identifier: MIT
#include "kernel.hpp"

#if defined(MXFP4_X86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace mxfp4 {
namespace {

#if defined(MXFP4_X86)
struct CpuId { unsigned eax, ebx, ecx, edx; };

CpuId cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(r[0]), static_cast<unsigned>(r[1]),
            static_cast<unsigned>(r[2]), static_cast<unsigned>(r[3])};
#else
    CpuId r;
    __cpuid_count(leaf, subleaf, r.eax, r.ebx, r.ecx, r.edx);
    return r;
#endif
}

bool ymm_enabled() noexcept {
#if defined(_MSC_VER)
    return (_xgetbv(0) & 6) == 6;
#else
    unsigned low, high;
    __asm__("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    return (low & 6) == 6;
#endif
}
#endif

Backend detect() noexcept {
#if defined(MXFP4_X86)
    if (cpuid(0).eax < 7) return Backend::scalar;
    constexpr unsigned required = (1u << 12) | (1u << 27) | (1u << 28); // FMA, OSXSAVE, AVX
    if ((cpuid(1).ecx & required) != required || !ymm_enabled()) return Backend::scalar;
    const auto features = cpuid(7);
    if (!(features.ebx & (1u << 5))) return Backend::scalar;
    if (features.eax >= 1 && (cpuid(7, 1).eax & (1u << 4))) return Backend::vnni;
    return Backend::avx2;
#else
    return Backend::scalar;
#endif
}
} // namespace

Backend best_backend() noexcept {
    static const Backend detected = detect();
    return detected;
}

bool available(Backend backend) noexcept {
    switch (backend) {
    case Backend::automatic:
    case Backend::scalar: return true;
    case Backend::avx2: return best_backend() != Backend::scalar;
    case Backend::vnni: return best_backend() == Backend::vnni;
    }
    return false;
}

detail::Kernel detail::resolve(Backend backend) noexcept {
    if (backend == Backend::automatic) backend = best_backend();
    if (!available(backend)) return nullptr;
#if defined(MXFP4_X86)
    if (backend == Backend::vnni) return vnni;
    if (backend == Backend::avx2) return avx2;
#endif
    return scalar;
}
} // namespace mxfp4
