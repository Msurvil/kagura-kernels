#pragma once

#include "spec_sim/model.hpp"

namespace spec_sim {

struct Simulation {
    std::uint64_t tokens;
    std::uint64_t cycles;
    double elapsed_us;
    double tokens_per_second;
};

// Charge the entire last cycle even when the output limit truncates its tokens.
[[nodiscard]] Simulation simulate(const Model& model, const Tree& tree, std::size_t draft_slots,
                                  std::uint64_t tokens, std::uint64_t seed);

} // namespace spec_sim
