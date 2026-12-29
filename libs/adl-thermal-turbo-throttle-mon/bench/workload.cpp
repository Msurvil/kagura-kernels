// SPDX-License-Identifier: MIT
#include "workload.hpp"

#if defined(ADL_HAVE_AVX2)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif
#endif

namespace workload {

std::uint32_t scalar(const std::uint8_t* a, const std::int8_t* b, std::size_t n) noexcept {
    std::uint32_t result = 0;
    for (std::size_t i = 0; i < n; ++i) {
        result += static_cast<std::uint32_t>(a[i] * b[i]);
    }
    return result;
}

namespace {
#if defined(ADL_HAVE_AVX2)
struct Registers {
    unsigned eax, ebx, ecx, edx;
};

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(r[0]), static_cast<unsigned>(r[1]),
            static_cast<unsigned>(r[2]), static_cast<unsigned>(r[3])};
#else
    Registers r{};
    __cpuid_count(leaf, subleaf, r.eax, r.ebx, r.ecx, r.edx);
    return r;
#endif
}

#if !defined(_MSC_VER)
__attribute__((target("xsave")))
#endif
bool ymm_enabled() noexcept {
    return (_xgetbv(0) & 6) == 6;
}

std::size_t supported() noexcept {
    constexpr unsigned required = (1u << 12) | (1u << 27) | (1u << 28); // FMA, OSXSAVE, AVX
    if (cpuid(0).eax < 7 || (cpuid(1).ecx & required) != required || !ymm_enabled()) {
        return 1;
    }
    const auto leaf7 = cpuid(7);
    if (!(leaf7.ebx & (1u << 5))) {
        return 1;
    }
#if defined(ADL_HAVE_VNNI)
    if (leaf7.eax >= 1 && (cpuid(7, 1).eax & (1u << 4))) {
        return 3;
    }
#endif
    return 2;
}
#endif
} // namespace

std::span<const Kernel> available() noexcept {
    static constexpr Kernel kernels[] = {
        {"scalar", scalar},
#if defined(ADL_HAVE_AVX2)
        {"AVX2", avx2},
#if defined(ADL_HAVE_VNNI)
        {"AVX-VNNI", vnni},
#endif
#endif
    };
#if defined(ADL_HAVE_AVX2)
    static const auto count = supported();
    return {kernels, count};
#else
    return kernels;
#endif
}

} // namespace workload
