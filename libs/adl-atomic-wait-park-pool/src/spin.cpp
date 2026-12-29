#include "spin.hpp"

#if ADL_PARK_X86
#if defined(_MSC_VER)
#include <intrin.h>
#if defined(__clang__) && !defined(__WAITPKG__)
// clang-cl's baseline immintrin.h omits this header even with a function target.
#include <waitpkgintrin.h>
#endif
#else
#include <cpuid.h>
#endif
#endif

namespace adl::detail {

#if ADL_PARK_X86
static bool has_waitpkg() noexcept {
    // CPUID.(EAX=7, ECX=0):ECX[5]. WAITPKG does not require AVX state.
#if defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[2] & (1 << 5)) != 0;
#else
    unsigned int eax, ebx, ecx, edx;
    return __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) &&
           (ecx & (1u << 5)) != 0;
#endif
}

// Isolate the instruction from the baseline code even under link-time optimization.
#if defined(_MSC_VER) && !defined(__clang__)
__declspec(noinline)
#else
__attribute__((target("waitpkg"), noinline))
#endif
void timed_pause() noexcept {
    // Request the lighter C0.1 state with a short absolute TSC deadline.
    (void)_tpause(1u, __rdtsc() + 128u);
}
#endif

spin_mode select_spin(spin_options options) noexcept {
    if (options.iterations == 0) {
        return spin_mode::disabled;
    }
#if ADL_PARK_X86
    return options.allow_waitpkg && has_waitpkg() ? spin_mode::tpause : spin_mode::pause;
#else
    return spin_mode::yield;
#endif
}

} // namespace adl::detail
