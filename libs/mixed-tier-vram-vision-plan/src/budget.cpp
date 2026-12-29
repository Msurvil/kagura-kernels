#include "vision_plan/budget.hpp"

#include <algorithm>
#include <numeric>

namespace vision_plan {
namespace {

constexpr std::uint32_t units_needed(std::uint32_t demand, std::uint32_t covered,
                                     std::uint32_t unit) noexcept {
    return demand > covered ? (demand - covered + unit - 1) / unit : 0;
}

} // namespace

Diagnostic validate(const Config& config, Residency text, VisionPeak peak) noexcept {
    const auto cap = config.hard_ceiling_mib;
    if (cap == 0 || cap > max_ceiling_mib) {
        return {Error::InvalidCeiling};
    }
    if (config.kv_page_mib == 0 || config.dyn_slot_mib == 0) {
        return {Error::InvalidUnitSize};
    }

    const auto fixed = config.fixed.total_mib();
    if (fixed > cap) {
        return {Error::StaticOverBudget, fixed - cap};
    }
    const Residency floors{config.min_active_kv_pages, config.min_dyn_slots};
    const auto minimum = config.resident_mib(floors);
    if (minimum > cap) {
        return {Error::FloorsOverBudget, minimum - cap};
    }
    if (text.kv_pages < floors.kv_pages || text.dyn_slots < floors.dyn_slots) {
        const Residency present{std::min(text.kv_pages, floors.kv_pages),
                                std::min(text.dyn_slots, floors.dyn_slots)};
        return {Error::BelowFloor, minimum - config.resident_mib(present)};
    }
    const auto current = config.resident_mib(text);
    if (current > cap) {
        return {Error::TextOverBudget, current - cap};
    }
    const auto at_peak = minimum + peak.total_mib();
    if (at_peak > cap) {
        return {Error::VisionOverBudget, at_peak - cap};
    }
    return {};
}

EvictionPlan solve_eviction(const Config& config, Residency resident, VisionPeak peak) noexcept {
    if (const auto status = validate(config, resident, peak); !status.ok()) {
        return {status};
    }
    const auto combined = config.resident_mib(resident) + peak.total_mib();
    if (combined <= config.hard_ceiling_mib) {
        return {};
    }

    // Validation bounds the deficit and every feasible release by the ceiling.
    const auto needed = static_cast<std::uint32_t>(combined - config.hard_ceiling_mib);
    const std::uint32_t page = config.kv_page_mib;
    const std::uint32_t slot = config.dyn_slot_mib;
    const auto available_pages = resident.kv_pages - config.min_active_kv_pages;
    const auto available_slots = resident.dyn_slots - config.min_dyn_slots;

    // Start at the fewest pages possible even with all removable slots gone.
    // A period of slot/g pages frees exactly as much as page/g slots.
    // Beyond one period, the earlier feasible page count is at least as good.
    const auto g = std::gcd(page, slot);
    const auto slot_capacity = available_slots * slot;
    auto pages = units_needed(needed, slot_capacity, page);
    const auto last = std::min(available_pages, pages + slot / g - 1);
    EvictionPlan best{{}, available_pages, available_slots, needed,
                      available_pages * page + slot_capacity};
    while (pages <= last) {
        const auto slots = units_needed(needed, pages * page, slot);
        const auto freed = pages * page + slots * slot;
        if (freed < best.freed_mib) {
            best = {{}, pages, slots, needed, freed};
        }
        // Releases are multiples of g. Less than g of excess is optimal.
        if (freed - needed < g || slots == 0) {
            break;
        }
        // More pages with the same number of slots can only waste memory.
        pages = units_needed(needed, (slots - 1) * slot, page);
    }
    return best;
}

} // namespace vision_plan
