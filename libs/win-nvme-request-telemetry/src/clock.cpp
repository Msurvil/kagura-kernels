#include "nvme_telemetry/clock.hpp"

#include <exception>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <time.h>
#endif

namespace nvme_telemetry {
namespace {

constexpr std::uint64_t billion = 1'000'000'000;
constexpr auto limit = (std::numeric_limits<std::uint64_t>::max)();

// Evaluate floor(part * 1e9 / frequency) for part < frequency.
std::uint64_t fraction_ns(std::uint64_t part, std::uint64_t frequency) noexcept {
    if (part <= limit / billion) {
        return part * billion / frequency;
    }

    // For exceptionally large counters, maintain quotient and remainder
    // while multiplying by each successive bit of the scale factor.
    std::uint64_t result = 0;
    std::uint64_t remainder = 0;
    const auto add = [&](std::uint64_t value) {
        if (remainder >= frequency - value) {
            remainder -= frequency - value;
            ++result;
        } else {
            remainder += value;
        }
    };
    for (auto mask = 1u << 29; mask != 0; mask >>= 1) {
        result *= 2;
        add(remainder);
        if ((billion & mask) != 0) {
            add(part);
        }
    }
    return result;
}

} // namespace

std::uint64_t ticks_to_ns(std::uint64_t ticks, std::uint64_t frequency) noexcept {
    if (frequency == 0) {
        return 0;
    }
    if (frequency == 10'000'000) {
        return ticks > limit / 100 ? limit : ticks * 100;
    }
    const auto seconds = ticks / frequency;
    if (seconds > limit / billion) {
        return limit;
    }
    const auto base = seconds * billion;
    const auto extra = fraction_ns(ticks % frequency, frequency);
    return extra > limit - base ? limit : base + extra;
}

#ifdef _WIN32

MonotonicClock::MonotonicClock() noexcept {
    LARGE_INTEGER rate;
    if (!QueryPerformanceFrequency(&rate) || rate.QuadPart <= 0) {
        std::terminate();
    }
    frequency_ = static_cast<std::uint64_t>(rate.QuadPart);
}

std::uint64_t MonotonicClock::now_ns() const noexcept {
    LARGE_INTEGER counter;
    if (!QueryPerformanceCounter(&counter)) {
        std::terminate();
    }
    return ticks_to_ns(static_cast<std::uint64_t>(counter.QuadPart), frequency_);
}

#else

MonotonicClock::MonotonicClock() noexcept = default;

std::uint64_t MonotonicClock::now_ns() const noexcept {
    timespec now{};
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &now) != 0) {
        std::terminate();
    }
    return static_cast<std::uint64_t>(now.tv_sec) * billion +
           static_cast<std::uint64_t>(now.tv_nsec);
}

#endif

} // namespace nvme_telemetry
