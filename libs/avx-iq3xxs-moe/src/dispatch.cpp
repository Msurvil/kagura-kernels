// SPDX-License-Identifier: MIT
#include "internal.hpp"

#if defined(IQ3XXS_AVX2)
#  if defined(_MSC_VER)
#    include <intrin.h>
#  else
#    include <cpuid.h>
#  endif
#endif

namespace iq3xxs {
namespace {

Backend detect() noexcept {
#if defined(IQ3XXS_AVX2)
    // AVX requires both hardware support and OS preservation of XMM/YMM.
#  if defined(_MSC_VER)
    int regs[4]{};
    __cpuidex(regs, 0, 0);
    if (regs[0] < 7) return Backend::Scalar;
    __cpuidex(regs, 1, 0);
    constexpr int mask = (1 << 27) | (1 << 28) | (1 << 12); // /arch:AVX2 also permits FMA
    if ((regs[2] & mask) != mask || (_xgetbv(0) & 6) != 6) return Backend::Scalar;
    __cpuidex(regs, 7, 0);
    if (!(regs[1] & (1 << 5))) return Backend::Scalar;
#    if defined(IQ3XXS_VNNI)
    if (regs[0] >= 1) {
        __cpuidex(regs, 7, 1);
        if (regs[0] & (1 << 4)) return Backend::AVXVNNI;
    }
#    endif
#  else
    // The compiler's AVX2 predicate includes the OSXSAVE/XGETBV checks.
    if (!__builtin_cpu_supports("avx2")) return Backend::Scalar;
#    if defined(IQ3XXS_VNNI)
    unsigned a, b, c, d;
    __cpuid_count(7, 0, a, b, c, d);
    if (a >= 1) {
        __cpuid_count(7, 1, a, b, c, d);
        if (a & (1u << 4)) return Backend::AVXVNNI;
    }
#    endif
#  endif
    return Backend::AVX2;
#else
    return Backend::Scalar;
#endif
}

} // namespace

Backend best_backend() noexcept {
    static const Backend detected = detect();
    return detected;
}

detail::Kernel detail::resolve(Backend b) noexcept {
    if (b == Backend::Auto) b = best_backend();
    if (b == Backend::Scalar) return scalar;
#if defined(IQ3XXS_AVX2)
    if (b == Backend::AVX2 && best_backend() != Backend::Scalar) return avx2;
#endif
#if defined(IQ3XXS_VNNI)
    if (b == Backend::AVXVNNI && best_backend() == Backend::AVXVNNI) return avxvnni;
#endif
    return nullptr;
}

bool available(Backend backend) noexcept { return detail::resolve(backend) != nullptr; }

} // namespace iq3xxs
