// SPDX-License-Identifier: MIT
#include "internal.hpp"

#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace iq1s {
namespace {

struct Registers { unsigned a, b, c, d; };

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, int(leaf), int(subleaf));
    return {unsigned(r[0]), unsigned(r[1]), unsigned(r[2]), unsigned(r[3])};
#else
    Registers r{};
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
    return r;
#endif
}

#if !defined(_MSC_VER)
__attribute__((target("xsave")))
#endif
bool ymm_enabled() noexcept {
    return (_xgetbv(0) & 6) == 6;
}

struct Capabilities { bool avx2, vnni; };

Capabilities detect() noexcept {
    if (cpuid(0).a < 7) return {};
    constexpr unsigned avx_osxsave = (1u << 28) | (1u << 27);
    if ((cpuid(1).c & avx_osxsave) != avx_osxsave || !ymm_enabled()) return {};
    const Registers ext = cpuid(7);
    if (!(ext.b & (1u << 5))) return {};
    return {true, ext.a >= 1 && (cpuid(7, 1).a & (1u << 4)) != 0};
}

} // namespace

bool supported(Kernel kernel) noexcept {
    static const auto caps = detect();
    switch (kernel) {
        case Kernel::AVX2_Baseline:
        case Kernel::AVX2_StaticLutDeferred: return caps.avx2;
        case Kernel::AVX_VNNI_Baseline:
        case Kernel::AVX_VNNI_StaticLutDeferred: return caps.vnni;
    }
    return false;
}

const char* name(Kernel kernel) noexcept {
    switch (kernel) {
        case Kernel::AVX2_Baseline: return "AVX2_Baseline";
        case Kernel::AVX2_StaticLutDeferred: return "AVX2_StaticLutDeferred";
        case Kernel::AVX_VNNI_Baseline: return "AVX_VNNI_Baseline";
        case Kernel::AVX_VNNI_StaticLutDeferred: return "AVX_VNNI_StaticLutDeferred";
    }
    return "unknown";
}

detail::Matvec detail::resolve(Kernel kernel) noexcept {
    if (!supported(kernel)) return nullptr;
    switch (kernel) {
        case Kernel::AVX2_Baseline: return avx2_baseline;
        case Kernel::AVX2_StaticLutDeferred: return avx2_deferred;
        case Kernel::AVX_VNNI_Baseline: return vnni_baseline;
        case Kernel::AVX_VNNI_StaticLutDeferred: return vnni_deferred;
    }
    return nullptr;
}

} // namespace iq1s
