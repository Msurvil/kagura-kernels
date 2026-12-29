#include "spin_park/spin_policy.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace spin_park {

SpinPolicy::SpinPolicy(SpinConfig config) : config_(config) {
    if (config.min_spin_us > config.max_spin_us ||
        !std::isfinite(config.k) || config.k < 0) {
        throw std::invalid_argument("invalid spin bounds or multiplier");
    }
}

std::uint32_t SpinPolicy::observe(Clock::time_point arrival) {
    if (active_) {
        if (arrival < previous_) {
            throw std::invalid_argument("dispatch timestamps must be monotonic");
        }
        using Microseconds = std::chrono::duration<double, std::micro>;
        // Subtracting timestamps on opposite sides of the clock epoch can
        // overflow the signed tick type for traces spanning its entire range.
        const double dt = previous_ < Clock::time_point{} && arrival >= Clock::time_point{}
            ? Microseconds(arrival.time_since_epoch()).count() -
              Microseconds(previous_.time_since_epoch()).count()
            : Microseconds(arrival - previous_).count();
        stats_.last_dt_us = dt;
        stats_.ewma_dt_us += (stats_.samples == 0 ? 1.0 : 0.25) * (dt - stats_.ewma_dt_us);

        intervals_[next_] = dt;
        next_ = (next_ + 1) % window_size;
        stats_.samples = std::min(stats_.samples + 1, window_size);
        // Nearest rank. Select in a copy so the ring retains arrival order.
        auto ordered = intervals_;
        const auto rank = (9 * stats_.samples + 9) / 10;
        auto percentile = ordered.begin() + (rank - 1);
        std::nth_element(ordered.begin(), percentile, ordered.begin() + stats_.samples);
        stats_.p90_dt_us = *percentile;
    }
    previous_ = arrival;
    active_ = true;
    return spin_budget_us();
}

std::uint32_t SpinPolicy::spin_budget_us() const noexcept {
    if (!active_) {
        return 0;
    }
    const double budget = std::clamp<double>(config_.k * stats_.p90_dt_us,
                                             config_.min_spin_us, config_.max_spin_us);
    return static_cast<std::uint32_t>(std::ceil(budget));
}

} // namespace spin_park
