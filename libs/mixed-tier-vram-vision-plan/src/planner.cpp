#include "vision_plan/planner.hpp"

#include <algorithm>

namespace vision_plan {

PlannerResult DualWorkloadPlanner::create(const Config& config, Residency text,
                                          VisionPeak design_peak) noexcept {
    const auto status = validate(config, text, design_peak);
    if (!status.ok()) {
        return {status, std::nullopt};
    }
    return {status, DualWorkloadPlanner(config, text)};
}

Snapshot DualWorkloadPlanner::snapshot() const noexcept {
    return {phase_, resident_, target_, delay_remaining_, config_.resident_mib(resident_),
            phase_ == Phase::VisionActive ? peak_mib_ : 0};
}

EvictionPlan DualWorkloadPlanner::begin_vision(VisionPeak peak) noexcept {
    if (phase_ != Phase::TextOnly && phase_ != Phase::PostVisionRegrow) {
        return {{Error::InvalidTransition}};
    }
    const auto plan = solve_eviction(config_, resident_, peak);
    if (!plan.status.ok()) {
        return plan;
    }
    before_shrink_ = phase_;
    after_shrink_ = {resident_.kv_pages - plan.kv_pages_to_offload,
                     resident_.dyn_slots - plan.dyn_slots_to_shrink};
    peak_mib_ = peak.total_mib();
    phase_ = Phase::VisionPrefillShrink;
    return plan;
}

Diagnostic DualWorkloadPlanner::activate_vision() noexcept {
    if (phase_ != Phase::VisionPrefillShrink) {
        return {Error::InvalidTransition};
    }
    resident_ = after_shrink_;
    delay_remaining_ = 0;
    phase_ = Phase::VisionActive;
    return {};
}

Diagnostic DualWorkloadPlanner::cancel_vision() noexcept {
    if (phase_ != Phase::VisionPrefillShrink) {
        return {Error::InvalidTransition};
    }
    phase_ = before_shrink_;
    peak_mib_ = 0;
    return {};
}

Diagnostic DualWorkloadPlanner::finish_vision() noexcept {
    if (phase_ != Phase::VisionActive) {
        return {Error::InvalidTransition};
    }
    peak_mib_ = 0;
    delay_remaining_ = config_.regrow_delay_turns;
    phase_ = Phase::PostVisionRegrow;
    return {};
}

TextPlan DualWorkloadPlanner::text_turn(Residency target) noexcept {
    if (phase_ != Phase::TextOnly && phase_ != Phase::PostVisionRegrow) {
        return {{Error::InvalidTransition}};
    }
    if (const auto status = validate(config_, target); !status.ok()) {
        return {status};
    }

    const auto previous = resident_;
    target_ = target;
    if (delay_remaining_ > 0) {
        --delay_remaining_;
        resident_.kv_pages = std::min(previous.kv_pages, target.kv_pages);
        resident_.dyn_slots = std::min(previous.dyn_slots, target.dyn_slots);
    } else {
        resident_ = target;
        phase_ = Phase::TextOnly;
    }
    // Both endpoints are bounded by max_ceiling_mib, since units are positive.
    const auto delta = [](std::uint32_t next, std::uint32_t prior) noexcept {
        return static_cast<std::int32_t>(next) - static_cast<std::int32_t>(prior);
    };
    return {{}, delta(resident_.kv_pages, previous.kv_pages),
            delta(resident_.dyn_slots, previous.dyn_slots)};
}

} // namespace vision_plan
