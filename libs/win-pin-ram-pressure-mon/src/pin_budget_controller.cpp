#include "pin_mon/pin_budget_controller.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <thread>

namespace pin_mon {
namespace {

// A cap change, admission and counter update must share one ordering, including
// on machines without a double-width compare/exchange. No I/O runs under this guard.
class StateGuard {
public:
    explicit StateGuard(std::atomic_flag& busy) noexcept : busy_(busy) {
        while (busy_.test_and_set(std::memory_order_acquire)) {
            while (busy_.test(std::memory_order_relaxed)) {
                std::this_thread::yield();
            }
        }
    }

    ~StateGuard() { busy_.clear(std::memory_order_release); }
    StateGuard(const StateGuard&) = delete;
    StateGuard& operator=(const StateGuard&) = delete;

private:
    std::atomic_flag& busy_;
};

constexpr std::uint64_t remaining(std::uint64_t limit, std::uint64_t used) noexcept {
    return limit > used ? limit - used : 0;
}

void saturating_add(std::uint64_t& counter, std::uint64_t delta) noexcept {
    constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
    counter += std::min(maximum - counter, delta);
}

Tier next_tier(const PinBudgetConfig& config, Tier previous, std::uint64_t free) noexcept {
    if (free <= config.hard_enter ||
        (previous == Tier::ColdStorage && free < config.hard_exit)) {
        return Tier::ColdStorage;
    }
    if (free <= config.soft_enter ||
        (previous != Tier::PinnedLocked && free < config.soft_exit)) {
        return Tier::PageableTier25;
    }
    return Tier::PinnedLocked;
}

} // namespace

PinBudgetController::PinBudgetController(PinBudgetConfig config) : config_(config) {
    if (!(config.hard_enter < config.hard_exit &&
          config.hard_exit < config.soft_enter &&
          config.soft_enter < config.soft_exit)) {
        throw std::invalid_argument("Expected hard_enter < hard_exit < soft_enter < soft_exit");
    }
}

PinSnapshot PinBudgetController::update(std::optional<HostRamSample> sample) noexcept {
    const StateGuard guard(busy_);
    if (!sample || sample->total_phys == 0 || sample->avail_phys > sample->total_phys) {
        state_.telemetry.reset();
        state_.tier = Tier::ColdStorage;
        state_.max_pin_bytes = 0;
        return state_;
    }

    state_.telemetry = sample;
    state_.max_pin_bytes = std::min(config_.pin_cap_bytes,
                                    remaining(sample->avail_phys, config_.safety_reserve));
    const auto commit_free = remaining(sample->commit_limit, sample->commit_used);
    state_.tier = next_tier(config_, state_.tier, std::min(sample->avail_phys, commit_free));
    return state_;
}

PinSnapshot PinBudgetController::snapshot() const noexcept {
    const StateGuard guard(busy_);
    return state_;
}

bool PinBudgetController::try_reserve_pin(std::uint64_t bytes) noexcept {
    if (bytes == 0) {
        return true;
    }
    const StateGuard guard(busy_);
    if (state_.tier != Tier::PinnedLocked ||
        bytes > remaining(state_.max_pin_bytes, state_.current_pinned)) {
        saturating_add(state_.rejected_attempts, 1);
        return false;
    }
    state_.current_pinned += bytes;
    state_.peak_pinned = std::max(state_.peak_pinned, state_.current_pinned);
    return true;
}

bool PinBudgetController::release_pin(std::uint64_t bytes) noexcept {
    const StateGuard guard(busy_);
    if (bytes > state_.current_pinned) {
        return false;
    }
    // Only charge the portion of this release that pays down a live request.
    saturating_add(state_.downgraded_bytes, std::min(bytes, state_.bytes_to_downgrade()));
    state_.current_pinned -= bytes;
    return true;
}

} // namespace pin_mon
