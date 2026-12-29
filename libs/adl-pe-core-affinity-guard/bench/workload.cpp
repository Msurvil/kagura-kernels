// SPDX-License-Identifier: MIT
#include "workload.hpp"

#if defined(ADL_X86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif
#endif

namespace load {

std::int32_t scalar(const bytes& x, const weights& w) noexcept {
    std::int32_t sum = 0;
    for (std::size_t i = 0; i < length; ++i) sum += x[i] * w[i];
    return sum;
}

#if defined(ADL_X86)
namespace {

struct registers {
    unsigned eax, ebx, ecx, edx;
};

registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int r[4]{};
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(r[0]), static_cast<unsigned>(r[1]),
            static_cast<unsigned>(r[2]), static_cast<unsigned>(r[3])};
#else
    registers r{};
    __cpuid_count(leaf, subleaf, r.eax, r.ebx, r.ecx, r.edx);
    return r;
#endif
}

#if !defined(_MSC_VER)
__attribute__((target("xsave")))
#endif
bool ymm_enabled() noexcept {
    return (_xgetbv(0) & 6u) == 6u;
}

std::size_t supported_count() noexcept {
    if (cpuid(0).eax < 7) return 1;
    constexpr unsigned features = (1u << 27) | (1u << 28) | (1u << 12); // OSXSAVE, AVX, FMA
    if ((cpuid(1).ecx & features) != features || !ymm_enabled()) return 1;
    const auto extended = cpuid(7);
    if (!(extended.ebx & (1u << 5))) return 1;
    if (extended.eax >= 1 && (cpuid(7, 1).eax & (1u << 4))) return 3;
    return 2;
}

} // namespace
#endif

std::span<const kernel> supported_kernels() noexcept {
    static constexpr kernel kernels[] = {
        {"scalar", scalar},
#if defined(ADL_X86)
        {"avx2", avx2},
        {"avx-vnni", vnni},
#endif
    };
#if defined(ADL_X86)
    return {kernels, supported_count()};
#else
    return kernels;
#endif
}

} // namespace load
