// SPDX-License-Identifier: MIT
#include "internal.hpp"

#if defined(IQ2XXS_HAS_AVX2)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif
#endif

namespace iq2xxs {
namespace {

#if defined(IQ2XXS_HAS_AVX2)
struct Registers {
    unsigned eax, ebx, ecx, edx;
};

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int regs[4];
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(regs[0]), static_cast<unsigned>(regs[1]),
            static_cast<unsigned>(regs[2]), static_cast<unsigned>(regs[3])};
#else
    Registers regs{};
    __cpuid_count(leaf, subleaf, regs.eax, regs.ebx, regs.ecx, regs.edx);
    return regs;
#endif
}

#if !defined(_MSC_VER)
__attribute__((target("xsave")))
#endif
bool ymm_enabled() noexcept {
    return (_xgetbv(0) & 6) == 6;
}
#endif

Backend detect() noexcept {
#if defined(IQ2XXS_HAS_AVX2)
    if (cpuid(0).eax < 7) return Backend::Scalar;
    // OSXSAVE and AVX must both be present before reading XCR0.
    constexpr unsigned needed = (1u << 27) | (1u << 28);
    if ((cpuid(1).ecx & needed) != needed || !ymm_enabled()) return Backend::Scalar;
    const auto features = cpuid(7);
    if (!(features.ebx & (1u << 5))) return Backend::Scalar;
#if defined(IQ2XXS_HAS_VNNI)
    // AVX-VNNI (VEX), distinct from AVX512_VNNI.
    if (features.eax >= 1 && (cpuid(7, 1).eax & (1u << 4))) return Backend::AVX_VNNI;
#endif
    return Backend::AVX2;
#else
    return Backend::Scalar;
#endif
}

} // namespace

Backend resolve_backend(Backend request) noexcept {
    static const Backend best = detect();
    if (request == Backend::Scalar || best == Backend::Scalar) return Backend::Scalar;
    if (request == Backend::AVX2) return Backend::AVX2;
    return best;
}

bool backend_available(Backend backend) noexcept {
    return backend == Backend::Auto || resolve_backend(backend) == backend;
}

detail::Kernels detail::kernels(Backend backend) noexcept {
    switch (resolve_backend(backend)) {
#if defined(IQ2XXS_HAS_VNNI)
    case Backend::AVX_VNNI: return {vnni_gemv, avx2_quantize};
#endif
#if defined(IQ2XXS_HAS_AVX2)
    case Backend::AVX2: return {avx2_gemv, avx2_quantize};
#endif
    default: return {scalar_gemv, scalar_quantize};
    }
}

} // namespace iq2xxs
