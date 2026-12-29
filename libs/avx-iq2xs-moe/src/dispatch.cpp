#include "internal.hpp"

#if defined(IQ2XS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#elif defined(IQ2XS_AVX2)
#include <cpuid.h>
#endif

namespace avx_iq2xs {
namespace {

#ifdef IQ2XS_AVX2
struct Registers { unsigned a, b, c, d; };

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#ifdef _MSC_VER
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(r[0]), static_cast<unsigned>(r[1]),
            static_cast<unsigned>(r[2]), static_cast<unsigned>(r[3])};
#else
    Registers r;
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
    return r;
#endif
}

bool os_saves_ymm() noexcept {
    constexpr unsigned required = (1u << 27) | (1u << 28); // OSXSAVE and AVX
    if ((cpuid(1).c & required) != required)
        return false;
#ifdef _MSC_VER
    return (_xgetbv(0) & 6) == 6;
#else
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (lo & 6) == 6;
#endif
}
#endif

Backend detect() noexcept {
#ifdef IQ2XS_AVX2
    if (cpuid(0).a < 7 || !os_saves_ymm())
        return Backend::Scalar;
    const auto features = cpuid(7);
    if (!(features.b & (1u << 5)))
        return Backend::Scalar;
#ifdef IQ2XS_AVXVNNI
    // AVX-VNNI (VEX), independent of the AVX-512 VNNI feature bit.
    if (features.a >= 1 && (cpuid(7, 1).a & (1u << 4)))
        return Backend::AVXVNNI;
#endif
    return Backend::AVX2;
#else
    return Backend::Scalar;
#endif
}

} // namespace

Backend best_backend() noexcept {
    static const Backend backend = detect();
    return backend;
}

bool available(Backend backend) noexcept {
    switch (backend) {
    case Backend::Auto:
    case Backend::Scalar: return true;
    case Backend::AVX2: return best_backend() != Backend::Scalar;
    case Backend::AVXVNNI: return best_backend() == Backend::AVXVNNI;
    default: return false;
    }
}

} // namespace avx_iq2xs
