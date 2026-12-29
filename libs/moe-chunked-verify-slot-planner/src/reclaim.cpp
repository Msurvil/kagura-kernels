#include "moe/reclaim.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace moe {

TraceAnalysis analyze_trace(
    std::span<const Batch> trace, std::span<const Placement> layers,
    std::span<const std::size_t> capacities, MemoryBudget budget) {
    if (layers.empty() || trace.empty() || trace.size() % layers.size() != 0) {
        throw std::invalid_argument("expected complete, nonempty verification steps");
    }
    if (capacities.empty()) {
        throw std::invalid_argument("expected at least one capacity");
    }
    if (budget.dynamic_slot_bytes == 0 || budget.core_expert_bytes == 0) {
        throw std::invalid_argument("expert and slot sizes must be positive");
    }

    const auto steps = trace.size() / layers.size();
    TraceAnalysis analysis;
    analysis.rows.reserve(capacities.size());
    std::vector<std::size_t> peak_waves(steps);
    std::vector<std::size_t> demand(steps);
    std::vector<Resident> storage;
    Plan plan;
    for (const auto slots : capacities) {
        if (slots > budget.baseline_slots) {
            throw std::invalid_argument("capacity exceeds the baseline");
        }
        const auto freed = budget.baseline_slots - slots;
        if (freed > std::numeric_limits<std::uint64_t>::max() / budget.dynamic_slot_bytes) {
            throw std::overflow_error("reclaimed bytes overflow");
        }
        ReclaimReport report;
        report.slots = slots;
        report.steps = steps;
        report.freed_bytes_per_layer = freed * budget.dynamic_slot_bytes;
        report.extra_core_per_layer = report.freed_bytes_per_layer / budget.core_expert_bytes;

        std::fill(peak_waves.begin(), peak_waves.end(), 0);
        storage.resize(slots);
        std::size_t layer_waves = 0;
        for (std::size_t layer = 0; layer < layers.size(); ++layer) {
            DynamicCache cache(storage);
            for (std::size_t step = 0; step < steps; ++step) {
                const auto& batch = trace[step * layers.size() + layer];
                const auto status = plan_layer(batch, layers[layer], cache, plan);
                if (status != Status::ok) {
                    throw std::invalid_argument("cannot plan step " + std::to_string(step) +
                        ", layer " + std::to_string(layer) + ", slots " + std::to_string(slots));
                }
                peak_waves[step] = std::max(peak_waves[step], plan.wave_count());
                // Residency changes the hit/miss split but never the total.
                if (analysis.rows.empty()) {
                    demand[step] = std::max(demand[step], plan.hit_count() + plan.miss_count());
                }
                layer_waves += plan.wave_count();
                report.cold_loads += plan.miss_count();
                cache.commit(plan);
            }
        }
        std::size_t step_waves = 0;
        for (const auto peak : peak_waves) {
            report.single_wave_steps += peak == 1;
            report.max_waves = std::max(report.max_waves, peak);
            step_waves += peak;
        }
        report.mean_waves = static_cast<double>(step_waves) / static_cast<double>(steps);
        report.mean_layer_waves = static_cast<double>(layer_waves) / static_cast<double>(trace.size());
        analysis.rows.push_back(report);
    }

    // At most floor(steps / 100) steps may spill. Preserve one slot if
    // any step needs dynamic work, even if only the top 1% do.
    analysis.slots_for_all_steps = *std::max_element(demand.begin(), demand.end());
    const auto cutoff = demand.begin() + static_cast<std::ptrdiff_t>(steps - steps / 100 - 1);
    std::nth_element(demand.begin(), cutoff, demand.end());
    analysis.slots_for_99_percent = analysis.slots_for_all_steps == 0
        ? 0 : std::max<std::size_t>(1, *cutoff);
    return analysis;
}

} // namespace moe
