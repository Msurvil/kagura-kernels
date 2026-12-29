#include "kernel.hpp"

#if defined(VNNI_IQ_X86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace vnni_iq {
namespace {

#if defined(VNNI_IQ_X86)
struct Registers { unsigned a, b, c, d; };

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(r[0]), static_cast<unsigned>(r[1]),
            static_cast<unsigned>(r[2]), static_cast<unsigned>(r[3])};
#else
    Registers r{};
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
    return r;
#endif
}

bool ymm_enabled() noexcept {
#if defined(_MSC_VER)
    return (_xgetbv(0) & 6) == 6;
#else
    unsigned low, high;
    __asm__ volatile ("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    return (low & 6) == 6;
#endif
}

Backend detect() noexcept {
    if (cpuid(0).a < 7) return Backend::scalar;
    constexpr unsigned needed = (1u << 12) | (1u << 27) | (1u << 28); // FMA, OSXSAVE, AVX
    if ((cpuid(1).c & needed) != needed || !ymm_enabled()) return Backend::scalar;
    const auto features = cpuid(7);
    if (!(features.b & (1u << 5))) return Backend::scalar; // AVX2
    if (features.a >= 1 && (cpuid(7, 1).a & (1u << 4))) return Backend::avx_vnni;
    return Backend::avx2;
}
#endif

} // namespace

bool supported(Backend backend) noexcept {
#if defined(VNNI_IQ_X86)
    static const Backend best = detect();
#else
    constexpr Backend best = Backend::scalar;
#endif
    switch (backend) {
    case Backend::automatic:
    case Backend::scalar: return true;
    case Backend::avx2: return best == Backend::avx2 || best == Backend::avx_vnni;
    case Backend::avx_vnni: return best == Backend::avx_vnni;
    }
    return false;
}

} // namespace vnni_iq
