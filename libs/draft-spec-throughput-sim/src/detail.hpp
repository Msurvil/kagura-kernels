#pragma once

#include "spec_sim/model.hpp"

namespace spec_sim::detail {

struct Prepared {
    double expected_tokens;
    VerifyLatency verify;
};

[[nodiscard]] inline double draft_time(const Tree& tree, DraftLatency d) {
    const auto extra_nodes = tree.positions() - 1 - tree.depth();
    return tree.depth() * d.step_us + extra_nodes * d.extra_node_us;
}

[[nodiscard]] std::optional<Prepared> prepare(const Model& model, const Tree& tree);
[[nodiscard]] Plan score(const Model& model, const Tree& tree, Prepared prepared,
                         Allocation allocation);
[[nodiscard]] bool better(const Plan& candidate, const Plan& incumbent);

} // namespace spec_sim::detail
