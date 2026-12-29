#include "spec_sim/simulate.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace spec_sim {

Simulation simulate(const Model& model, const Tree& tree, std::size_t draft_slots,
                    std::uint64_t tokens, std::uint64_t seed) {
    const auto plan = model.evaluate(tree, draft_slots);
    if (!plan || tokens == 0) {
        throw std::invalid_argument("simulation requires a feasible plan and positive token count");
    }
    std::mt19937_64 rng(seed);
    std::uint64_t generated = 0;
    std::uint64_t cycles = 0;
    double now_us = 0.0;
    while (generated < tokens) {
        // All branches are drafted before any rejection is known.
        if (tree.depth() != 0) {
            const auto latency = model.hardware().draft[draft_slots];
            unsigned width = 1;
            for (unsigned count : tree.children()) {
                width *= count;
                now_us += latency.step_us + (width - 1) * latency.extra_node_us;
            }
        }
        now_us += plan->verify_us;
        ++cycles;

        // Sample each sibling separately along the surviving path.
        std::uint64_t emitted = 1; // A correction on rejection or a bonus after full acceptance.
        std::size_t level = 0;
        for (unsigned count : tree.children()) {
            const double alpha = model.acceptance()[level++];
            bool accepted = false;
            for (unsigned i = 0; i < count; ++i) {
                const double draw = static_cast<double>(rng() >> 11) * 0x1.0p-53;
                if (draw < alpha) {
                    accepted = true;
                    break;
                }
            }
            if (!accepted) {
                break;
            }
            ++emitted;
        }
        generated += std::min(emitted, tokens - generated);
    }
    if (!std::isfinite(now_us)) {
        throw std::overflow_error("simulation time overflow");
    }
    return {generated, cycles, now_us, 1e6 * static_cast<double>(generated) / now_us};
}

} // namespace spec_sim
