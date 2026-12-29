#pragma once

#include "moe/chunked_slot_planner.hpp"

#include <vector>

namespace moe {

struct MemoryBudget {
    std::size_t baseline_slots;
    std::uint64_t dynamic_slot_bytes;
    std::uint64_t core_expert_bytes;
};

struct ReclaimReport {
    std::size_t slots{};
    std::size_t steps{};
    std::size_t single_wave_steps{};
    std::size_t max_waves{};
    double mean_waves{};       // mean of per-step maxima across layers
    double mean_layer_waves{}; // mean across individual layer calls
    std::size_t cold_loads{};
    std::uint64_t freed_bytes_per_layer{};
    std::uint64_t extra_core_per_layer{};

    [[nodiscard]] double single_wave_percent() const noexcept {
        if (steps == 0) {
            return 0.0;
        }
        return 100.0 * static_cast<double>(single_wave_steps) / static_cast<double>(steps);
    }
    [[nodiscard]] double freed_mib_per_layer() const noexcept {
        return static_cast<double>(freed_bytes_per_layer) / (1024.0 * 1024.0);
    }
};

struct TraceAnalysis {
    // Minimum feasible capacities for this trace at fixed placement. These
    // thresholds need not be among the requested capacities or fit the budget.
    std::size_t slots_for_99_percent{};
    std::size_t slots_for_all_steps{};
    std::vector<ReclaimReport> rows;
};

// Offline replay. Trace order is [step][layer], with one placement per layer.
// Each (capacity, layer) starts empty. Throws std::invalid_argument for malformed
// inputs or an infeasible trace, std::overflow_error for an oversized byte budget.
[[nodiscard]] TraceAnalysis analyze_trace(
    std::span<const Batch> trace, std::span<const Placement> layers,
    std::span<const std::size_t> capacities, MemoryBudget budget);

} // namespace moe
