#pragma once

#include "spec_sim/model.hpp"

namespace spec_sim {

struct Solution {
    Plan best;
    Plan coordinate_best;
    std::size_t coordinate_rounds;
    std::size_t pruned_trees;
};

// Optimize speculative trees alone at one fixed S.
[[nodiscard]] std::optional<Plan> best_at_slots(
    const Model& model, std::span<const Tree> grid, std::size_t draft_slots);

// Includes the target-only option even if the grid is empty.
[[nodiscard]] Solution optimize(const Model& model, std::span<const Tree> grid);

} // namespace spec_sim
