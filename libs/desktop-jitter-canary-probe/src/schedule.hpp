#pragma once

#include <chrono>

namespace jitter_canary::detail {

using Tick = std::chrono::time_point<std::chrono::steady_clock, std::chrono::microseconds>;

// Advance to the first future deadline on the original time grid. A long
// stall contributes one observation, with no burst of synthetic catch-up ticks.
constexpr Tick next_deadline(Tick target, Tick actual, std::chrono::microseconds period) noexcept {
    if (actual <= target) {
        return target + period;
    }
    return actual + (period - (actual - target) % period);
}

} // namespace jitter_canary::detail
