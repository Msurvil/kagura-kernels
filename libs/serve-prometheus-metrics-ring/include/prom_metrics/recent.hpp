#pragma once

#include "prom_metrics/atomic.hpp"

#include <chrono>
#include <limits>

namespace prom_metrics {

struct RecentSummary {
    std::size_t count{};
    double per_second{};
    std::uint64_t p50{}, p90{}, p95{}, p99{};
    bool complete{true};
};

// A bounded event log. Writers publish individual samples without waiting for
// a dashboard reader. The dashboard pays the cost of sorting retained values.
class RecentRing {
public:
    using Clock = std::chrono::steady_clock;
    RecentRing(std::size_t capacity, std::chrono::milliseconds window);

    // Reject negative values and skip a slot if another producer has lapped
    // this one or still owns the preceding generation.
    bool observe(std::uint64_t value, Clock::time_point now = Clock::now()) noexcept;
    template<std::signed_integral T>
    bool observe(T value, Clock::time_point now = Clock::now()) noexcept {
        return value >= 0 && observe(static_cast<std::uint64_t>(value), now);
    }
    template<std::floating_point T>
    bool observe(T, Clock::time_point = Clock::now()) = delete;
    RecentSummary summary(Clock::time_point now = Clock::now()) const;

private:
    struct Slot {
        std::atomic<std::uint64_t> stamp{0};
        std::atomic<std::int64_t> time{0};
        std::atomic<std::uint64_t> value{0};
    };
    void note_loss(std::int64_t time) noexcept;

    const std::size_t capacity_;
    const std::chrono::milliseconds window_;
    const std::unique_ptr<Slot[]> slots_;
    alignas(cache_line) std::atomic<std::uint64_t> next_{0};
    std::atomic<std::int64_t> lost_through_{std::numeric_limits<std::int64_t>::min()};
};

} // namespace prom_metrics
