// SPDX-License-Identifier: MIT
#include <t25/dot.hpp>

#include "dot_internal.hpp"

#include <limits>

#if defined(T25_X86)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace t25 {
namespace {

#if defined(T25_X86)
struct registers {
    unsigned eax, ebx, ecx, edx;
};

registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int r[4];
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

dot_backend detect() noexcept {
    constexpr unsigned required = (1u << 12) | (1u << 27) | (1u << 28); // FMA, OSXSAVE, AVX
    if (cpuid(0).eax < 7 || (cpuid(1).ecx & required) != required || !ymm_enabled()) {
        return dot_backend::scalar;
    }
    const auto features = cpuid(7);
    if (!(features.ebx & (1u << 5))) {
        return dot_backend::scalar;
    }
    if (features.eax >= 1 && (cpuid(7, 1).eax & (1u << 4))) {
        return dot_backend::avx_vnni;
    }
    return dot_backend::avx2;
}
#endif

} // namespace

dot_backend active_dot_backend() noexcept {
#if defined(T25_X86)
    static const auto selected = detect();
    return selected;
#else
    return dot_backend::scalar;
#endif
}

std::optional<std::int64_t> dot_u8s8(std::span<const std::uint8_t> a,
                                     std::span<const std::int8_t> w) noexcept {
    constexpr auto limit = std::numeric_limits<std::int64_t>::max() / (255 * 128);
    if (a.size() != w.size() || a.size() > static_cast<std::uint64_t>(limit)) {
        return std::nullopt;
    }
#if defined(T25_X86)
    switch (active_dot_backend()) {
    case dot_backend::avx_vnni:
        return detail::dot_vnni(a.data(), w.data(), a.size());
    case dot_backend::avx2:
        return detail::dot_avx2(a.data(), w.data(), a.size());
    default:
        break;
    }
#endif
    return detail::dot_scalar(a.data(), w.data(), a.size());
}

} // namespace t25
