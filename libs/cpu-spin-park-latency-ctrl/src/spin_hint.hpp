#pragma once

#include <thread>

#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace spin_park::detail {

#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
inline bool has_waitpkg() noexcept {
#if defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[2] & (1 << 5)) != 0;
#else
    unsigned int a, b, c, d;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (c & (1u << 5));
#endif
}

// Keep the optional instruction out of the baseline instruction set. A short
// deadline bounds how long a spinner goes without checking for work or idle.
#if !defined(_MSC_VER)
__attribute__((target("waitpkg")))
#endif
inline void timed_pause() noexcept {
    (void)_tpause(0, __rdtsc() + 512);
}

inline void spin_hint(bool timed) noexcept {
    if (timed) {
        timed_pause();
    } else {
        _mm_pause();
    }
}
#else
inline bool has_waitpkg() noexcept { return false; }
inline void spin_hint(bool) noexcept { std::this_thread::yield(); }
#endif

} // namespace spin_park::detail
