// SPDX-License-Identifier: MIT
#include "kernels.hpp"
#include <stdexcept>
#include <thread>
#if defined(MPRAM_X86)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace mpram {
namespace {

struct Features {
    bool avx2{}, vnni{}, waitpkg{};
};

#if defined(MPRAM_X86)
struct Registers {
    unsigned a, b, c, d;
};
Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#ifdef _MSC_VER
    int v[4];
    __cpuidex(v, leaf, subleaf);
    return std::bit_cast<Registers>(v);
#else
    Registers r;
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
    return r;
#endif
}

#ifndef _MSC_VER
__attribute__((target("xsave")))
#endif
bool ymm_enabled() noexcept {
    return (_xgetbv(0) & 6) == 6;
}

#ifndef _MSC_VER
__attribute__((target("waitpkg")))
#endif
void timed_pause() noexcept {
    _tpause(0, __rdtsc() + 512);
}
#endif

Features detect() noexcept {
    Features f;
#if defined(MPRAM_X86)
    if (cpuid(0).a < 7) return f;
    const auto extended = cpuid(7);
    f.waitpkg = extended.c & (1u << 5);
    constexpr auto required = (1u << 12) | (1u << 27) | (1u << 28); // FMA, OSXSAVE, AVX
    f.avx2 = (cpuid(1).c & required) == required && (extended.b & (1u << 5)) && ymm_enabled();
    f.vnni = f.avx2 && extended.a >= 1 && (cpuid(7, 1).a & (1u << 4));
#endif
    return f;
}

const Features& features() noexcept {
    static const Features f = detect();
    return f;
}
} // namespace

bool available(Backend b) noexcept {
    switch (b) {
        case Backend::automatic:
        case Backend::scalar: return true;
        case Backend::avx2: return features().avx2;
        case Backend::avx_vnni: return features().vnni;
    }
    return false;
}

bool has_waitpkg() noexcept { return features().waitpkg; }

const detail::Kernels& detail::resolve(Backend b) {
    if (!available(b)) throw std::invalid_argument("unsupported kernel backend");
#if defined(MPRAM_X86)
    if (b == Backend::avx_vnni || (b == Backend::automatic && features().vnni)) return avx_vnni;
    if (b == Backend::avx2 || (b == Backend::automatic && features().avx2)) return avx2;
#endif
    return scalar;
}

void detail::warm_pause(bool waitpkg) noexcept {
#if defined(MPRAM_X86)
    if (waitpkg) timed_pause();
    else _mm_pause();
#else
    (void)waitpkg;
    std::this_thread::yield();
#endif
}
} // namespace mpram
