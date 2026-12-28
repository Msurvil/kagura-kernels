// SPDX-License-Identifier: MIT
#include "detail.hpp"

#if defined(IQ4XS_HAS_AVX2)
#  if defined(_MSC_VER)
#    include <intrin.h>
#  else
#    include <cpuid.h>
#  endif
#endif

namespace iq4xs {
namespace {
#if defined(IQ4XS_HAS_AVX2)
struct Registers { unsigned a, b, c, d; };

Registers query(unsigned leaf, unsigned subleaf = 0) noexcept {
#  if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {unsigned(r[0]), unsigned(r[1]), unsigned(r[2]), unsigned(r[3])};
#  else
    Registers r;
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
    return r;
#  endif
}

bool ymm_enabled() noexcept {
#  if defined(_MSC_VER)
    return (_xgetbv(0) & 6) == 6;
#  else
    unsigned low, high;
    __asm__ volatile ("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    return (low & 6) == 6;
#  endif
}
#endif

Backend detect() noexcept {
#if defined(IQ4XS_HAS_AVX2)
    constexpr unsigned osxsave_avx = (1u << 27) | (1u << 28);
    if (query(0).a < 7 || (query(1).c & osxsave_avx) != osxsave_avx || !ymm_enabled())
        return Backend::Scalar;
    const auto features = query(7);
    if (!(features.b & (1u << 5))) return Backend::Scalar;
#  if defined(IQ4XS_HAS_VNNI)
    if (features.a >= 1 && (query(7, 1).a & (1u << 4))) return Backend::AVXVNNI;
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

detail::Kernel detail::resolve(Backend backend) noexcept {
    if (backend == Backend::Auto) backend = best_backend();
    if (backend == Backend::Scalar) return scalar;
#if defined(IQ4XS_HAS_AVX2)
    if (backend == Backend::AVX2 && best_backend() != Backend::Scalar) return avx2;
#endif
#if defined(IQ4XS_HAS_VNNI)
    if (backend == Backend::AVXVNNI && best_backend() == Backend::AVXVNNI) return vnni;
#endif
    return nullptr;
}

bool available(Backend backend) noexcept { return detail::resolve(backend) != nullptr; }

const char* backend_name(Backend backend) noexcept {
    switch (backend) {
    case Backend::Auto: return "Auto";
    case Backend::Scalar: return "Scalar";
    case Backend::AVX2: return "AVX2";
    case Backend::AVXVNNI: return "AVX-VNNI";
    }
    return "Unknown";
}
} // namespace iq4xs
