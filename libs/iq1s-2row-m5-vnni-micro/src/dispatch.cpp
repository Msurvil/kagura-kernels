// SPDX-License-Identifier: MIT
#include "internal.hpp"
#if IQ1S_X86
# if defined(_MSC_VER)
#  include <intrin.h>
#  include <immintrin.h>
# else
#  include <cpuid.h>
# endif
#endif

namespace iq1s {
namespace {
#if IQ1S_X86
struct Registers { unsigned a, b, c, d; };
Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
# if defined(_MSC_VER)
    int regs[4];
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    return std::bit_cast<Registers>(regs);
# else
    Registers r;
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
    return r;
# endif
}
bool ymm_enabled() noexcept {
# if defined(_MSC_VER)
    return (_xgetbv(0) & 6) == 6;
# else
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (lo & 6) == 6;
# endif
}
#endif
Backend detect() noexcept {
#if IQ1S_X86
    if (cpuid(0).a < 7) return Backend::scalar;
    constexpr unsigned avx_osxsave = (1u << 28) | (1u << 27);
    if ((cpuid(1).c & avx_osxsave) != avx_osxsave || !ymm_enabled()) return Backend::scalar;
    const auto features = cpuid(7);
    if (!(features.b & (1u << 5))) return Backend::scalar;
    // CPUID.7.1:EAX[4] is AVX-VNNI. AVX512_VNNI is a different feature.
    if (features.a >= 1 && (cpuid(7,1).a & (1u << 4))) return Backend::avx_vnni;
    return Backend::avx2;
#else
    return Backend::scalar;
#endif
}
} // namespace

Backend best_backend() noexcept {
    static const auto cpu = detect();
    return cpu;
}
bool supported(Backend b) noexcept {
    switch (b) {
        case Backend::automatic:
        case Backend::scalar: return true;
        case Backend::avx2: return best_backend() != Backend::scalar;
        case Backend::avx_vnni: return best_backend() == Backend::avx_vnni;
    }
    return false;
}
const char* name(Backend b) noexcept {
    switch (b) {
        case Backend::automatic: return "auto";
        case Backend::scalar: return "scalar";
        case Backend::avx2: return "AVX2";
        case Backend::avx_vnni: return "AVX-VNNI";
    }
    return "unknown";
}
detail::Kernels detail::select(Backend backend, std::size_t m) noexcept {
    if (backend == Backend::automatic) backend = best_backend();
    if (!supported(backend) || m == 0 || m > 8) return {};
#if IQ1S_X86
    if (backend == Backend::avx_vnni) return vnni(m);
    if (backend == Backend::avx2) return avx2(m);
#endif
    return scalar(m);
}
} // namespace iq1s
