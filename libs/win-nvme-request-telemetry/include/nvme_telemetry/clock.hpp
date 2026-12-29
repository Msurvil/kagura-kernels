#pragma once

#include <cstdint>
#include <limits>

namespace nvme_telemetry {

// Convert a counter reading by rounding down, saturating on overflow.
// Zero frequency is invalid and returns zero.
[[nodiscard]] std::uint64_t ticks_to_ns(std::uint64_t ticks, std::uint64_t frequency) noexcept;

class MonotonicClock {
public:
    MonotonicClock() noexcept;
    [[nodiscard]] std::uint64_t now_ns() const noexcept;

private:
#ifdef _WIN32
    std::uint64_t frequency_;
#endif
};

class MockClock {
public:
    constexpr explicit MockClock(std::uint64_t start = 0, std::uint64_t step = 0) noexcept
        : current_(start), step_(step) {}

    [[nodiscard]] constexpr std::uint64_t now_ns() noexcept {
        const auto value = current_;
        advance(step_);
        return value;
    }

    constexpr void advance(std::uint64_t delta) noexcept {
        constexpr auto limit = (std::numeric_limits<std::uint64_t>::max)();
        current_ = delta > limit - current_ ? limit : current_ + delta;
    }

private:
    std::uint64_t current_;
    std::uint64_t step_;
};

} // namespace nvme_telemetry
