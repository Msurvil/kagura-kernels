#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace spin_park {

struct SpinConfig {
    std::uint32_t min_spin_us = 500;
    std::uint32_t max_spin_us = 2000;
    double k = 1.25;
    bool use_tpause = false;
};

struct ArrivalStats {
    double last_dt_us = 0;
    double ewma_dt_us = 0;
    double p90_dt_us = 0;
    std::size_t samples = 0;
};

// Single-producer policy. Supplying the timestamp also allows deterministic replay.
class SpinPolicy {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr std::size_t window_size = 32;

    explicit SpinPolicy(SpinConfig config = {});
    std::uint32_t observe(Clock::time_point arrival);
    void end_round() noexcept { active_ = false; }
    [[nodiscard]] std::uint32_t spin_budget_us() const noexcept;
    [[nodiscard]] ArrivalStats stats() const noexcept { return stats_; }

private:
    SpinConfig config_;
    Clock::time_point previous_{};
    bool active_ = false;
    ArrivalStats stats_;
    std::array<double, window_size> intervals_{};
    std::size_t next_ = 0;
};

} // namespace spin_park
