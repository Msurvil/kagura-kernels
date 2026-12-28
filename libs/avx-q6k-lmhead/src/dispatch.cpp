// SPDX-License-Identifier: MIT
#include "detail.hpp"

#ifdef Q6K_HAVE_AVX2
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif
#endif

namespace q6k {
namespace {

#ifdef Q6K_HAVE_AVX2
struct Registers {
    unsigned a, b, c, d;
};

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

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("xsave")))
#endif
bool ymm_enabled() noexcept {
    return (_xgetbv(0) & 6) == 6;
}
#endif

Backend detect() noexcept {
#ifdef Q6K_HAVE_AVX2
    if (cpuid(0).a < 7) return Backend::Scalar;
    constexpr unsigned osxsave_avx = (1u << 27) | (1u << 28);
    if ((cpuid(1).c & osxsave_avx) != osxsave_avx || !ymm_enabled()) return Backend::Scalar;
    const auto features = cpuid(7);
    if (!(features.b & (1u << 5))) return Backend::Scalar;
#ifdef Q6K_HAVE_VNNI
    if (features.a >= 1 && (cpuid(7, 1).a & (1u << 4))) return Backend::AVX_VNNI;
#endif
    return Backend::AVX2;
#else
    return Backend::Scalar;
#endif
}

}  // namespace

Backend best_backend() noexcept {
    static const auto best = detect();
    return best;
}

detail::Kernel* detail::resolve(Backend backend) noexcept {
    if (backend == Backend::Auto) backend = best_backend();
    switch (backend) {
    case Backend::Scalar: return scalar;
#ifdef Q6K_HAVE_AVX2
    case Backend::AVX2: return best_backend() != Backend::Scalar ? avx2 : nullptr;
#ifdef Q6K_HAVE_VNNI
    case Backend::AVX_VNNI: return best_backend() == Backend::AVX_VNNI ? avx_vnni : nullptr;
#endif
#endif
    default: return nullptr;
    }
}

bool backend_available(Backend backend) noexcept {
    return detail::resolve(backend) != nullptr;
}

}  // namespace q6k
