// SPDX-License-Identifier: MIT
#include <mxfp4/mxfp4.hpp>

#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace mxfp4 {
namespace {
struct Registers {
    unsigned a, b, c, d;
};

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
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

bool ymm_enabled() noexcept {
#if defined(_MSC_VER)
    return (_xgetbv(0) & 6) == 6;
#else
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (lo & 6) == 6;
#endif
}

Backend detect() noexcept {
    if (cpuid(0).a < 7) return Backend::Scalar;
    constexpr unsigned required = (1u << 12) | (1u << 27) | (1u << 28); // FMA, OSXSAVE, AVX
    if ((cpuid(1).c & required) != required || !ymm_enabled()) return Backend::Scalar;
    const Registers features = cpuid(7);
    if ((features.b & (1u << 5)) == 0) return Backend::Scalar;
    if (features.a >= 1 && (cpuid(7, 1).a & (1u << 4))) return Backend::AVX_VNNI;
    return Backend::AVX2;
}
} // namespace

Backend best_backend() noexcept {
    static const Backend cached = detect();
    return cached;
}

bool supported(Backend backend) noexcept {
    switch (backend) {
    case Backend::Auto:
    case Backend::Scalar: return true;
    case Backend::AVX2: return best_backend() != Backend::Scalar;
    case Backend::AVX_VNNI: return best_backend() == Backend::AVX_VNNI;
    }
    return false;
}

} // namespace mxfp4
