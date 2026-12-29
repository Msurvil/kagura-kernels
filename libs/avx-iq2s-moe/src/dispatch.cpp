// SPDX-License-Identifier: MIT
#include "internal.hpp"

#if defined(IQ2S_HAVE_AVX2)
#  if defined(_MSC_VER)
#    include <intrin.h>
#  else
#    include <cpuid.h>
#  endif
#endif

namespace iq2s {
namespace {

#if defined(IQ2S_HAVE_AVX2)
struct CpuId {
    unsigned a, b, c, d;
};

CpuId query(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int info[4];
    __cpuidex(info, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(info[0]), static_cast<unsigned>(info[1]),
            static_cast<unsigned>(info[2]), static_cast<unsigned>(info[3])};
#else
    CpuId result{};
    __cpuid_count(leaf, subleaf, result.a, result.b, result.c, result.d);
    return result;
#endif
}

bool os_saves_ymm() noexcept {
    constexpr unsigned required = (1U << 27) | (1U << 28); // OSXSAVE, AVX
    if ((query(1).c & required) != required) return false;
#if defined(_MSC_VER)
    const auto xcr = _xgetbv(0);
#else
    unsigned xcr, high;
    __asm__("xgetbv" : "=a"(xcr), "=d"(high) : "c"(0));
#endif
    return (xcr & 6) == 6;
}
#endif

Backend detect() noexcept {
#if defined(IQ2S_HAVE_AVX2)
    if (query(0).a < 7 || !os_saves_ymm()) return Backend::Scalar;
    const auto features = query(7);
    if (!(features.b & (1U << 5))) return Backend::Scalar;
#  if defined(IQ2S_HAVE_AVX_VNNI)
    // AVX-VNNI is the VEX form, independent of AVX-512 VNNI.
    if (features.a >= 1 && (query(7, 1).a & (1U << 4))) return Backend::AVX_VNNI;
#  endif
    return Backend::AVX2;
#else
    return Backend::Scalar;
#endif
}

} // namespace

Backend best_backend() noexcept {
    static const Backend best = detect();
    return best;
}

detail::Kernel detail::resolve(Backend backend) noexcept {
    if (backend == Backend::Auto) backend = best_backend();
    switch (backend) {
    case Backend::Scalar: return scalar;
#if defined(IQ2S_HAVE_AVX2)
    case Backend::AVX2: return best_backend() == Backend::Scalar ? nullptr : avx2;
#endif
#if defined(IQ2S_HAVE_AVX_VNNI)
    case Backend::AVX_VNNI: return best_backend() == Backend::AVX_VNNI ? avx_vnni : nullptr;
#endif
    default: return nullptr;
    }
}

bool available(Backend backend) noexcept {
    return detail::resolve(backend) != nullptr;
}

} // namespace iq2s
