#pragma once

#include <adl/waitpkg.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>

namespace adl::waitpkg::detail {

struct registers {
    std::uint32_t eax{}, ebx{}, ecx{}, edx{};

    static constexpr registers from_msvc(const int (&words)[4]) noexcept {
        return std::bit_cast<registers>(words);
    }
};

template<class Cpuid>
constexpr cpu_features detect(Cpuid cpuid) noexcept {
    cpu_features features;
    const auto basic = cpuid(0).eax;
    if (basic >= 1) {
        features.tsc = (cpuid(1).edx & (1u << 4)) != 0;
    }
    if (basic >= 7) {
        features.waitpkg = (cpuid(7).ecx & (1u << 5)) != 0;
    }
    if (cpuid(0x80000000u).eax >= 0x80000007u) {
        features.invariant_tsc = (cpuid(0x80000007u).edx & (1u << 8)) != 0;
    }
    return features;
}

constexpr std::optional<strategy> resolve(strategy requested, bool can_tpause) noexcept {
    switch (requested) {
    case strategy::c0_2:
    case strategy::c0_1:
        return can_tpause ? requested : strategy::pause;
    case strategy::pause:
    case strategy::spin:
    case strategy::yield:
        return requested;
    }
    return std::nullopt;
}

struct sample {
    std::uint64_t ticks{};
    std::chrono::nanoseconds elapsed{};
};

inline constexpr std::size_t window_count = 7;
using samples = std::array<sample, window_count>;

// Require a majority within 1% of the median. A long sleep is fine because
// the denominator is actual elapsed time. Very short windows amplify noise.
inline double estimate_rate(const samples& windows) noexcept {
    std::array<double, window_count> rates{};
    for (std::size_t i = 0; i < windows.size(); ++i) {
        const auto [ticks, elapsed] = windows[i];
        if (elapsed >= std::chrono::milliseconds{1}) {
            rates[i] = static_cast<double>(ticks) / static_cast<double>(elapsed.count());
        }
    }
    std::sort(rates.begin(), rates.end());
    const auto median = rates[rates.size() / 2];
    const auto agreeing = std::count_if(rates.begin(), rates.end(), [median](double rate) {
        return std::abs(rate - median) <= median * 0.01;
    });
    return agreeing > static_cast<int>(window_count / 2) ? median : 0.0;
}

// The shortest accepted sample spans 1,000,000 ns. Even the largest
// representable tick count therefore scales safely to these short intervals.
inline std::uint64_t ticks_for(std::chrono::nanoseconds interval, double rate) noexcept {
    return static_cast<std::uint64_t>(std::ceil(static_cast<double>(interval.count()) * rate));
}

inline std::chrono::nanoseconds compensate(std::chrono::nanoseconds target,
                                           std::chrono::nanoseconds observed) noexcept {
    // Limit the effect of coarse timers, scheduler latency and outliers.
    const auto limit = target / 4;
    return target + std::clamp(target - observed, -limit, limit);
}

// TPAUSE can return on interrupts or at an OS-imposed cap. Always retry
// against the original absolute deadline. Subtraction handles TSC rollover.
template<class Read, class Step>
inline void wait_ticks(std::uint64_t interval, Read read, Step step) noexcept {
    const std::uint64_t start = read();
    const std::uint64_t deadline = start + interval;
    do {
        step(deadline);
    } while (read() - start < interval);
}

template<class Read, class Tpause>
inline void wait_tpause(std::uint64_t interval, strategy hint, Read read, Tpause pause) noexcept {
    const auto control = static_cast<std::uint32_t>(hint);
    wait_ticks(interval, read, [=](std::uint64_t deadline) { pause(control, deadline); });
}

} // namespace adl::waitpkg::detail
