#include "spec_sim/optimizer.hpp"
#include "detail.hpp"

#include <algorithm>

namespace spec_sim {

bool detail::better(const Plan& candidate, const Plan& incumbent) {
    if (candidate.tokens_per_second != incumbent.tokens_per_second) {
        return candidate.tokens_per_second > incumbent.tokens_per_second;
    }
    if (candidate.allocation.draft_slots != incumbent.allocation.draft_slots) {
        return candidate.allocation.draft_slots < incumbent.allocation.draft_slots;
    }
    if (candidate.tree.positions() != incumbent.tree.positions()) {
        return candidate.tree.positions() < incumbent.tree.positions();
    }
    return std::ranges::lexicographical_compare(candidate.tree.children(), incumbent.tree.children());
}

std::optional<Plan> best_at_slots(const Model& model, std::span<const Tree> grid,
                                  std::size_t draft_slots) {
    const auto allocation = model.allocate(draft_slots);
    if (!allocation) {
        return std::nullopt;
    }
    std::optional<Plan> best;
    for (const auto& tree : grid) {
        if (tree.depth() == 0) {
            continue;
        }
        if (auto prepared = detail::prepare(model, tree)) {
            auto plan = detail::score(model, tree, *prepared, *allocation);
            if (!best || detail::better(plan, *best)) {
                best = plan;
            }
        }
    }
    return best;
}

namespace {

void scan_slots(const Model& model, const Tree& tree, detail::Prepared prepared, Plan& best) {
    // Memory use only increases with S. The measured latencies need not be monotone.
    for (std::size_t s = 0; const auto allocation = model.allocate(s); ++s) {
        auto plan = detail::score(model, tree, prepared, *allocation);
        if (detail::better(plan, best)) {
            best = plan;
        }
    }
}

} // namespace

Solution optimize(const Model& model, std::span<const Tree> grid) {
    const auto ar = model.baseline();
    Solution result{ar, ar, 0, 0};

    // Alternate the joint depth/shape coordinate and the slot coordinate.
    // Keep moving in the speculative subspace even if AR wins the first round.
    std::size_t s = 0;
    while (auto candidate = best_at_slots(model, grid, s)) {
        ++result.coordinate_rounds;
        const auto tree = candidate->tree;
        scan_slots(model, tree, *detail::prepare(model, tree), *candidate);
        if (detail::better(*candidate, result.coordinate_best)) {
            result.coordinate_best = *candidate;
        }
        if (candidate->allocation.draft_slots == s) {
            break;
        }
        s = candidate->allocation.draft_slots;
    }
    if (result.coordinate_rounds == 0) {
        return result;
    }

    result.best = result.coordinate_best;
    auto cheapest = model.hardware().draft.front();
    for (const auto& d : model.hardware().draft) {
        cheapest.step_us = std::min(cheapest.step_us, d.step_us);
        cheapest.extra_node_us = std::min(cheapest.extra_node_us, d.extra_node_us);
    }
    for (const auto& tree : grid) {
        if (tree.depth() == 0) {
            continue;
        }
        const auto prepared = detail::prepare(model, tree);
        if (!prepared) {
            continue;
        }
        // Independent minima and no eviction are optimistic even if no S attains both.
        const double lower_us = detail::draft_time(tree, cheapest) + prepared->verify.base_us;
        const double upper = 1e6 * prepared->expected_tokens / lower_us;
        if (upper < result.best.tokens_per_second) {
            ++result.pruned_trees;
            continue;
        }
        scan_slots(model, tree, *prepared, result.best);
    }
    return result;
}

} // namespace spec_sim
