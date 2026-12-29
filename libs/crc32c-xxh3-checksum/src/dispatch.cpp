// SPDX-License-Identifier: MIT
#include "internal.hpp"

#if defined(CHECKSUM_X86_64) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace checksum {
namespace {

struct Features {
    bool sse42 = false;
    bool avx2 = false;
};

Features detect() noexcept {
    Features cpu;
#ifdef CHECKSUM_X86_64
#ifdef _MSC_VER
    int regs[4];
    __cpuid(regs, 0);
    const int max_leaf = regs[0];
    if (max_leaf >= 1) {
        __cpuidex(regs, 1, 0);
        cpu.sse42 = (regs[2] & (1 << 20)) != 0;
        // AVX instructions require OS support for saving both XMM and YMM.
        constexpr int osxsave_avx = (1 << 27) | (1 << 28);
        if (max_leaf >= 7 && (regs[2] & osxsave_avx) == osxsave_avx &&
            (_xgetbv(0) & 6) == 6) {
            __cpuidex(regs, 7, 0);
            cpu.avx2 = (regs[1] & (1 << 5)) != 0;
        }
    }
#else
    // The compiler's CPUID helper also checks XCR0 for AVX2.
    __builtin_cpu_init();
    cpu.sse42 = __builtin_cpu_supports("sse4.2") != 0;
    cpu.avx2 = __builtin_cpu_supports("avx2") != 0;
#endif
#endif
    return cpu;
}

const Features& features() noexcept {
    static const Features cpu = detect();
    return cpu;
}

} // namespace

Crc32cHasher::Crc32cHasher(Crc32cBackend backend) noexcept
    : backend_(backend != Crc32cBackend::Scalar && features().sse42
                   ? Crc32cBackend::SSE42 : Crc32cBackend::Scalar) {}

FastHash64::FastHash64(FastHashBackend backend) noexcept
    : backend_(backend != FastHashBackend::Scalar && features().avx2
                   ? FastHashBackend::AVX2 : FastHashBackend::Scalar) {
    reset();
}

} // namespace checksum
