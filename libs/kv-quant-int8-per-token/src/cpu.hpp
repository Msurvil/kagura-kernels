// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
#include <intrin.h>
#elif defined(__i386__) || defined(__x86_64__)
#include <cpuid.h>
#endif

namespace kv_int8::detail {
struct Cpu {
    bool avx2_fma = false;
    bool f16c = false;
    bool avx_vnni = false;
};

inline Cpu detect_cpu() noexcept {
    Cpu cpu;
#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
    struct Regs { unsigned a, b, c, d; };
    const auto cpuid = [](unsigned leaf, unsigned subleaf) {
#if defined(_MSC_VER)
        int r[4];
        __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
        return Regs{static_cast<unsigned>(r[0]), static_cast<unsigned>(r[1]),
                    static_cast<unsigned>(r[2]), static_cast<unsigned>(r[3])};
#else
        Regs r;
        __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
        return r;
#endif
    };
    if (cpuid(0, 0).a < 7) return cpu;
    const unsigned flags = cpuid(1, 0).c;
    constexpr unsigned required = (1u << 27) | (1u << 28) | (1u << 12); // OSXSAVE, AVX, FMA
    if ((flags & required) != required) return cpu;
#if defined(_MSC_VER)
    const auto xcr0 = _xgetbv(0);
#else
    unsigned xcr0, high;
    __asm__ volatile("xgetbv" : "=a"(xcr0), "=d"(high) : "c"(0));
#endif
    if ((xcr0 & 6) != 6) return cpu; // OS saves both XMM and YMM state
    const auto features = cpuid(7, 0);
    cpu.avx2_fma = (features.b & (1u << 5)) != 0;
    cpu.f16c = (flags & (1u << 29)) != 0;
    cpu.avx_vnni = features.a >= 1 && (cpuid(7, 1).a & (1u << 4)) != 0;
#endif
    return cpu;
}
} // namespace kv_int8::detail
