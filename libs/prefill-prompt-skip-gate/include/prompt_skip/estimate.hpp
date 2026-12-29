#pragma once

#include <cstdint>
#include <span>

namespace prompt_skip {

struct Work {
    std::uint64_t flops = 0;
    std::uint64_t weight_bytes = 0;
};

struct CostModel {
    Work fixed;      // Once per layer, even if no rows are selected.
    Work per_row;    // Once per retained token.
    std::uint64_t flops_per_causal_pair = 0; // Query i reads all keys through i.
};

struct Estimate {
    Work dense;
    Work gated;

    [[nodiscard]] double flop_reduction_pct() const noexcept;
    [[nodiscard]] double weight_reduction_pct() const noexcept;
    Estimate& operator+=(const Estimate& layer);
};

// Checked integer accounting. Nonbinary masks and counter overflow are errors.
[[nodiscard]] Estimate estimate(std::span<const std::uint8_t> keep_mask, CostModel model);

} // namespace prompt_skip
