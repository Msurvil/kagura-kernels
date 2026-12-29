#pragma once

#include <cstddef>
#include <optional>
#include <span>

namespace spec_draft {

struct Estimate {
    std::size_t depth{};
    double expected_committed{};
    double round_ms{};
    double ms_per_token{};
    double speedup{};
    bool beats_baseline{};
};

struct Model {
    double alpha{};         // Conditional acceptance probability.
    double draft_cost_ms{}; // Cost per draft token.
    double baseline_ms{};   // M=1 cost per committed token.

    // A positive K requires a positive total verification cost for that K.
    [[nodiscard]] std::optional<Estimate> evaluate(std::size_t k, double verify_ms) const noexcept;

    // Entry i is the cost of verifying K = i + 1. K = 0 denotes the baseline.
    [[nodiscard]] std::optional<Estimate> optimal(std::span<const double> verify_ms) const noexcept;
};

} // namespace spec_draft
