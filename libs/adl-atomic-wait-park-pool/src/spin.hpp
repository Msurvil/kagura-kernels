#pragma once

#include <adl/atomic_wait_park_pool.hpp>

#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
#define ADL_PARK_X86 1
#include <immintrin.h>
#else
#define ADL_PARK_X86 0
#include <thread>
#endif

namespace adl::detail {

spin_mode select_spin(spin_options options) noexcept;

#if ADL_PARK_X86
void timed_pause() noexcept;
#endif

// Called only within a nonzero iteration budget.
inline void spin_once([[maybe_unused]] spin_mode mode) noexcept {
#if ADL_PARK_X86
    if (mode == spin_mode::tpause) {
        timed_pause();
    } else {
        _mm_pause();
    }
#else
    std::this_thread::yield();
#endif
}

} // namespace adl::detail
