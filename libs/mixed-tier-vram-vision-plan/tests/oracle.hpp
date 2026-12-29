#pragma once

#include "check.hpp"

namespace oracle {

using namespace vision_plan;

inline std::uint64_t charge(const Config& c, Residency r, VisionPeak peak = {}) {
    const auto& f = c.fixed;
    return std::uint64_t{f.driver_headroom_mib} + f.runtime_scratch_mib
           + f.static_expert_core_mib + f.non_expert_weights_mib
           + std::uint64_t{c.dyn_slot_mib} * r.dyn_slots
           + std::uint64_t{c.kv_page_mib} * r.kv_pages
           + peak.activations_mib + peak.weights_mib;
}

// Visit every legal final residency, maximizing bytes retained, then pages.
inline void verify(const Config& c, Residency start, VisionPeak peak, const EvictionPlan& plan) {
    bool found = false;
    Residency best{};
    std::uint64_t best_charge = 0;
    for (auto s = c.min_dyn_slots; s <= start.dyn_slots; ++s) {
        for (auto k = c.min_active_kv_pages; k <= start.kv_pages; ++k) {
            const auto used = charge(c, {k, s}, peak);
            if (used <= c.hard_ceiling_mib &&
                (!found || used > best_charge || (used == best_charge && k > best.kv_pages))) {
                found = true;
                best = {k, s};
                best_charge = used;
            }
        }
    }
    if (!found) {
        const auto floor_peak = charge(c, {c.min_active_kv_pages, c.min_dyn_slots}, peak);
        CHECK(plan.status.code == Error::VisionOverBudget);
        CHECK(plan.status.shortfall_mib == floor_peak - c.hard_ceiling_mib);
        CHECK(plan.kv_pages_to_offload == 0 && plan.dyn_slots_to_shrink == 0);
        return;
    }

    const auto initial = charge(c, start, peak);
    const auto needed = initial > c.hard_ceiling_mib ? initial - c.hard_ceiling_mib : 0;
    CHECK(plan.status.ok() && plan.status.shortfall_mib == 0);
    CHECK(plan.needed_mib == needed && plan.freed_mib == initial - best_charge);
    CHECK(plan.kv_pages_to_offload == start.kv_pages - best.kv_pages);
    CHECK(plan.dyn_slots_to_shrink == start.dyn_slots - best.dyn_slots);
}

} // namespace oracle
