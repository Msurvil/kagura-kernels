// SPDX-License-Identifier: MIT
#include "backoff.hpp"
#include "doorbell/doorbell.hpp"

#if DOORBELL_X86
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace doorbell {
namespace {

bool detect_waitpkg() noexcept {
#if DOORBELL_X86
    constexpr unsigned waitpkg_bit = 1u << 5;
#if defined(_MSC_VER)
    int regs[4]{};
    __cpuidex(regs, 0, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 7, 0);
    return (static_cast<unsigned>(regs[2]) & waitpkg_bit) != 0;
#else
    unsigned a{}, b{}, c{}, d{};
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (c & waitpkg_bit) != 0;
#endif
#else
    return false;
#endif
}

} // namespace

bool waitpkg_supported() noexcept {
    static const bool available = detect_waitpkg();
    return available;
}

// Keep WAITPKG out of baseline code, even under link-time optimization.
#if DOORBELL_X86 && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("waitpkg"), noinline))
#elif DOORBELL_X86 && defined(_MSC_VER)
__declspec(noinline)
#endif
void detail::timed_pause(std::uint32_t cycles) noexcept {
#if DOORBELL_X86
    (void)_tpause(0, __rdtsc() + cycles);
#else
    (void)cycles;
    pause_once();
#endif
}

} // namespace doorbell
