// SPDX-License-Identifier: MIT
#include <lmhead/lmhead.hpp>

#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace lmhead {
namespace {
struct Registers {
    unsigned a, b, c, d;
};

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int result[4];
    __cpuidex(result, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(result[0]), static_cast<unsigned>(result[1]),
            static_cast<unsigned>(result[2]), static_cast<unsigned>(result[3])};
#else
    Registers r{};
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
    return r;
#endif
}

bool ymm_enabled() noexcept {
#if defined(_MSC_VER)
    return (_xgetbv(0) & 6u) == 6u;
#else
    unsigned low, high;
    __asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    return (low & 6u) == 6u;
#endif
}

Backend detect() noexcept {
    if (cpuid(0).a < 7) return Backend::scalar;
    constexpr unsigned required = (1u << 12) | (1u << 27) | (1u << 28); // FMA, OSXSAVE, AVX
    if ((cpuid(1).c & required) != required || !ymm_enabled()) return Backend::scalar;
    const auto features = cpuid(7);
    if (!(features.b & (1u << 5))) return Backend::scalar;
    if (features.a >= 1 && (cpuid(7, 1).a & (1u << 4))) return Backend::avx_vnni;
    return Backend::avx2;
}
} // namespace

bool available(Backend backend) noexcept {
    static const Backend cpu = detect();
    switch (backend) {
    case Backend::automatic:
    case Backend::scalar: return true;
    case Backend::avx2: return cpu != Backend::scalar;
    case Backend::avx_vnni: return cpu == Backend::avx_vnni;
    }
    return false;
}
} // namespace lmhead
