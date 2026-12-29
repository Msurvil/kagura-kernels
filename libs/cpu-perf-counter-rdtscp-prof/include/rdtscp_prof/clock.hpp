#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

#if !defined(RDTSCP_PROF_FORCE_STEADY) && (defined(__x86_64__) || defined(_M_X64))
#define RDTSCP_PROF_X64 1
#if defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#else
#include <x86intrin.h>
#endif
#endif

namespace rdtscp_prof {
namespace detail {

[[nodiscard]] inline std::uint64_t read_ticks(bool native) noexcept {
#ifdef RDTSCP_PROF_X64
    if (native) {
        unsigned aux;
        // RDTSCP waits for prior instructions and loads. Keep younger work
        // behind this timestamp, including when the compiler inlines us.
        std::atomic_signal_fence(std::memory_order_seq_cst);
        const auto ticks = __rdtscp(&aux);
        _mm_lfence();
        std::atomic_signal_fence(std::memory_order_seq_cst);
        return ticks;
    }
#else
    (void)native;
#endif
    using namespace std::chrono;
    return static_cast<std::uint64_t>(
        duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

} // namespace detail

struct ClockInfo {
    double tsc_ghz;
    double verification_error;
    bool uses_rdtscp;

    [[nodiscard]] std::uint64_t read() const noexcept {
        return detail::read_ticks(uses_rdtscp);
    }
};

// All profilers in a process use the same tick scale, including worker threads.
[[nodiscard]] const ClockInfo& clock_info() noexcept;

[[nodiscard]] inline double tsc_ghz() noexcept {
    return clock_info().tsc_ghz;
}

[[nodiscard]] inline std::uint64_t read_cycles() noexcept {
    return clock_info().read();
}

} // namespace rdtscp_prof
