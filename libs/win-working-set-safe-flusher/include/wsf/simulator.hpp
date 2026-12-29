#pragma once

#include "wsf/flusher.hpp"

#include <span>

namespace wsf {

// One initially resident 64-page region per class. A set bit references that
// page once, after the pressure decision for this step.
struct SimulationStep {
    std::uint64_t epoch;
    std::uint64_t free_bytes;
    std::uint64_t hot_pages = 0;
    std::uint64_t tier2_pages = 0;
    std::uint64_t file_pages = 0;
    std::uint64_t scratch_pages = 0;
};

struct ResidencyStats {
    std::uint64_t pages_evicted = 0;
    std::uint64_t soft_faults = 0;
    std::uint64_t tier2_accesses = 0;
    std::uint64_t tier2_hits = 0;

    [[nodiscard]] double tier2_hit_rate() const noexcept;
};

struct SimulationResult {
    ResidencyStats global;
    ResidencyStats targeted;
    std::uint64_t scans = 0;

    [[nodiscard]] std::uint64_t faults_prevented() const noexcept;
    [[nodiscard]] double fault_reduction_percent() const noexcept;
};

// Epochs must be nondecreasing. No native trim operations are invoked.
[[nodiscard]] SimulationResult simulate(std::span<const SimulationStep> trace,
                                        PolicyConfig config);

} // namespace wsf
