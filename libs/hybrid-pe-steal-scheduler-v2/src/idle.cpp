// SPDX-License-Identifier: MIT
#include "platform.hpp"

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace hybrid::detail {

bool has_waitpkg() noexcept {
#ifdef _MSC_VER
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 7, 0);
    return (regs[2] & (1 << 5)) != 0;
#else
    unsigned a, b, c, d;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (c & (1u << 5));
#endif
}

// Keep the optional instruction out of the baseline code path. Check for
// new work between short TSC intervals, even with a long spin budget.
#ifdef _MSC_VER
__declspec(noinline)
#else
__attribute__((target("waitpkg"), noinline))
#endif
static void timed_pause() noexcept {
    _tpause(0, __rdtsc() + 512);
}

void idle_hint(bool waitpkg) noexcept {
    if (waitpkg) timed_pause();
    else _mm_pause();
}

} // namespace hybrid::detail

#else
#include <thread>
namespace hybrid::detail {
bool has_waitpkg() noexcept { return false; }
void idle_hint(bool) noexcept { std::this_thread::yield(); }
} // namespace hybrid::detail
#endif
