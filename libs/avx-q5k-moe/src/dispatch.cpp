// SPDX-License-Identifier: MIT
#include "internal.hpp"

#if defined(Q5K_HAVE_AVX2)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace q5k {
namespace {

#if defined(Q5K_HAVE_AVX2)
struct Registers {
    unsigned a, b, c, d;
};

Registers cpuid(int leaf, int subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, leaf, subleaf);
    return std::bit_cast<Registers>(r);
#else
    Registers r;
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
    return r;
#endif
}

#if !defined(_MSC_VER)
__attribute__((target("xsave")))
#endif
bool os_has_ymm() noexcept {
    return (_xgetbv(0) & 6u) == 6u;
}
#endif

Backend detect() noexcept {
#if defined(Q5K_HAVE_AVX2)
    if (cpuid(0).a < 7) return Backend::Scalar;
    constexpr unsigned osxsave_avx = (1u << 27) | (1u << 28);
    if ((cpuid(1).c & osxsave_avx) != osxsave_avx || !os_has_ymm())
        return Backend::Scalar;
    const auto features = cpuid(7);
    if (!(features.b & (1u << 5))) return Backend::Scalar;
#if defined(Q5K_HAVE_AVXVNNI)
    if (features.a >= 1 && (cpuid(7, 1).a & (1u << 4))) return Backend::AVXVNNI;
#endif
    return Backend::AVX2;
#else
    return Backend::Scalar;
#endif
}

}  // namespace

Backend best_backend() noexcept {
    static const Backend result = detect();
    return result;
}

detail::Kernel detail::resolve(Backend backend) noexcept {
    if (backend == Backend::Auto) backend = best_backend();
    if (backend == Backend::Scalar) return scalar;
#if defined(Q5K_HAVE_AVX2)
    if (backend == Backend::AVX2 && best_backend() != Backend::Scalar) return avx2;
#if defined(Q5K_HAVE_AVXVNNI)
    if (backend == Backend::AVXVNNI && best_backend() == Backend::AVXVNNI) return avx_vnni;
#endif
#endif
    return nullptr;
}

bool available(Backend backend) noexcept {
    return detail::resolve(backend) != nullptr;
}

}  // namespace q5k
