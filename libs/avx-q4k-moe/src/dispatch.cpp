// SPDX-License-Identifier: MIT
#include "detail.hpp"

#if defined(Q4K_HAVE_AVX2)
#  if defined(_MSC_VER)
#    include <intrin.h>
#  else
#    include <cpuid.h>
#    include <immintrin.h>
#  endif
#endif

namespace avx_q4k_moe {
namespace {

#if defined(Q4K_HAVE_AVX2)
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

#if !defined(_MSC_VER)
__attribute__((target("xsave")))
#endif
bool os_saves_ymm() noexcept {
    return (_xgetbv(0) & 6) == 6;
}
#endif

Backend detect() noexcept {
#if defined(Q4K_HAVE_AVX2)
    if (cpuid(0).a < 7) return Backend::Scalar;
    constexpr unsigned avx_osxsave = (1u << 28) | (1u << 27);
    if ((cpuid(1).c & avx_osxsave) != avx_osxsave || !os_saves_ymm())
        return Backend::Scalar;
    const auto features = cpuid(7);
    if (!(features.b & (1u << 5))) return Backend::Scalar;
#  if defined(Q4K_HAVE_AVX_VNNI)
    if (features.a >= 1 && (cpuid(7, 1).a & (1u << 4))) return Backend::AVX_VNNI;
#  endif
    return Backend::AVX2;
#else
    return Backend::Scalar;
#endif
}

} // namespace

Backend best_backend() noexcept {
    static const Backend selected = detect();
    return selected;
}

detail::Kernels detail::resolve(Backend backend) noexcept {
    const auto best = best_backend();
    if (backend == Backend::Auto) backend = best;
    switch (backend) {
    case Backend::Scalar: return {scalar, quantize_scalar};
#if defined(Q4K_HAVE_AVX2)
    case Backend::AVX2:
        if (best != Backend::Scalar) return {avx2, quantize_avx2};
        break;
#endif
#if defined(Q4K_HAVE_AVX_VNNI)
    case Backend::AVX_VNNI:
        if (best == Backend::AVX_VNNI) return {avx_vnni, quantize_avx2};
        break;
#endif
    default: break;
    }
    return {};
}

bool available(Backend backend) noexcept {
    return detail::resolve(backend).matmul != nullptr;
}

} // namespace avx_q4k_moe
