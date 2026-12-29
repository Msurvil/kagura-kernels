#pragma once

#include "vision_plan/budget.hpp"

#include <optional>

namespace vision_plan {

enum class Phase { TextOnly, VisionPrefillShrink, VisionActive, PostVisionRegrow };

struct Snapshot {
    Phase phase{};
    Residency resident{};
    Residency text_target{};
    std::uint32_t delay_remaining{};
    std::uint64_t resident_mib{};
    std::uint64_t active_vision_mib{};

    [[nodiscard]] constexpr std::uint64_t total_mib() const noexcept {
        return resident_mib + active_vision_mib;
    }
    constexpr bool operator==(const Snapshot&) const noexcept = default;
};

// Negative deltas release capacity. Apply all releases before any growth.
struct TextPlan {
    Diagnostic status{};
    std::int32_t kv_page_delta{};
    std::int32_t dyn_slot_delta{};
};

struct PlannerResult;

class DualWorkloadPlanner {
public:
    // An optional design peak detects impossible image workloads at startup.
    [[nodiscard]] static PlannerResult create(const Config& config, Residency text,
                                              VisionPeak design_peak = {}) noexcept;

    [[nodiscard]] Snapshot snapshot() const noexcept;

    // The caller must complete the returned releases before activate_vision().
    [[nodiscard]] EvictionPlan begin_vision(VisionPeak peak) noexcept;
    [[nodiscard]] Diagnostic activate_vision() noexcept;
    // Cancel only if none of the releases were applied, or after rolling them back.
    [[nodiscard]] Diagnostic cancel_vision() noexcept;
    // Call once the encoder allocations have been released.
    [[nodiscard]] Diagnostic finish_vision() noexcept;

    // A successful turn commits both the new target and the indicated deltas.
    [[nodiscard]] TextPlan text_turn(Residency target) noexcept;
    [[nodiscard]] TextPlan text_turn() noexcept { return text_turn(target_); }

private:
    DualWorkloadPlanner(const Config& config, Residency text) noexcept
        : config_(config), resident_(text), target_(text) {}

    Config config_;
    Residency resident_;
    Residency target_;
    Phase phase_{Phase::TextOnly};
    std::uint32_t delay_remaining_{};
    Phase before_shrink_{Phase::TextOnly};
    Residency after_shrink_{};
    std::uint64_t peak_mib_{};
};

struct PlannerResult {
    Diagnostic status;
    std::optional<DualWorkloadPlanner> planner;
};

} // namespace vision_plan
