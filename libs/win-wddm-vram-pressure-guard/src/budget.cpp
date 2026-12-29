#include "wddm/budget.hpp"

#include <limits>

namespace wddm {
namespace {

void charge(VramBudget& sample, std::uint64_t bytes) noexcept {
    const auto available = sample.free_dedicated_vram();
    if (bytes <= available) {
        sample.dedicated_usage_bytes += bytes;
        return;
    }
    sample.dedicated_usage_bytes = sample.dedicated_budget_bytes;
    const auto spill = bytes - available;
    constexpr auto limit = (std::numeric_limits<std::uint64_t>::max)();
    sample.shared_spill_bytes += spill > limit - sample.shared_spill_bytes
        ? limit - sample.shared_spill_bytes : spill;
}

} // namespace

bool ReplayBudgetSource::query(VramBudget& sample) noexcept {
    if (next_ == frames_.size()) {
        return false;
    }
    const auto& frame = frames_[next_++];
    sample = {frame.dedicated_budget_bytes, 0, 0};
    charge(sample, frame.fixed_usage_bytes);
    charge(sample, frame.dwm_bytes);
    charge(sample, workload_);
    return true;
}

} // namespace wddm
