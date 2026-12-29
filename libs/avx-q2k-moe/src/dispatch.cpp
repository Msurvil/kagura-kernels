// SPDX-License-Identifier: MIT
#include "internal.hpp"

#if defined(Q2K_HAS_AVX2)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace q2k {
namespace {

#if defined(Q2K_HAS_AVX2)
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
    Registers r{};
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
    return r;
#endif
}

unsigned xcr0_low() noexcept {
#if defined(_MSC_VER)
    return static_cast<unsigned>(_xgetbv(0));
#else
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return lo;
#endif
}
#endif

Backend detect() noexcept {
#if defined(Q2K_HAS_AVX2)
    if (cpuid(0).a < 7) return Backend::Scalar;
    constexpr unsigned osxsave_avx = (1u << 27) | (1u << 28);
    if ((cpuid(1).c & osxsave_avx) != osxsave_avx || (xcr0_low() & 6u) != 6u)
        return Backend::Scalar;
    const auto ext = cpuid(7);
    if (!(ext.b & (1u << 5))) return Backend::Scalar;
#if defined(Q2K_HAS_AVXVNNI)
    // AVX-VNNI uses VEX encoding and does not require AVX-512 state.
    if (ext.a >= 1 && (cpuid(7, 1).a & (1u << 4))) return Backend::AVXVNNI;
#endif
    return Backend::AVX2;
#else
    return Backend::Scalar;
#endif
}

}  // namespace

Backend best_backend() noexcept {
    static const Backend best = detect();
    return best;
}

detail::Kernel detail::resolve(Backend backend) noexcept {
    if (backend == Backend::Auto) backend = best_backend();
    switch (backend) {
    case Backend::Scalar: return scalar;
#if defined(Q2K_HAS_AVX2)
    case Backend::AVX2: return best_backend() != Backend::Scalar ? avx2 : nullptr;
#endif
#if defined(Q2K_HAS_AVXVNNI)
    case Backend::AVXVNNI: return best_backend() == Backend::AVXVNNI ? avx_vnni : nullptr;
#endif
    default: return nullptr;
    }
}

bool available(Backend backend) noexcept {
    return detail::resolve(backend) != nullptr;
}

}  // namespace q2k
