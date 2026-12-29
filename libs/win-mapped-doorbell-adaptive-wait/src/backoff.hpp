// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <cstdint>

#if !defined(_M_ARM64EC) && (defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__))
#define DOORBELL_X86 1
#include <immintrin.h>
#else
#define DOORBELL_X86 0
#endif

namespace doorbell::detail {

inline void pause_once() noexcept {
#if DOORBELL_X86
    _mm_pause();
#elif defined(__aarch64__) && !defined(_MSC_VER)
    __asm__ volatile("yield");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

void timed_pause(std::uint32_t cycles) noexcept;

} // namespace doorbell::detail
