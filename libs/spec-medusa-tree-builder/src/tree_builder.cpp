// SPDX-License-Identifier: MIT
#include <spec_medusa_tree_builder/tree_builder.hpp>

#include <algorithm>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace spec_medusa {
namespace {

using Index = std::size_t;
using Mass = long double;

bool valid_probability(double p) {
    return p >= 0.0 && p <= 1.0;
}

bool valid_links(std::span<const Node> tree, const Node& node) noexcept {
    if (node.depth == 0 || node.depth > tree.size()) {
        return false;
    }
    if (node.depth == 1) {
        return node.parent_index == no_parent;
    }
    return node.parent_index < tree.size() &&
           tree[node.parent_index].depth == node.depth - 1;
}

struct Candidate {
    Node node;
    Mass mass;

    bool operator<(const Candidate& other) const {
        if (mass != other.mass) {
            return mass < other.mass;
        }
        // Prefer shallow nodes, then smaller parent and rank indices on ties.
        return std::tie(node.depth, node.parent_index, node.rank_choice) >
               std::tie(other.node.depth, other.node.parent_index, other.node.rank_choice);
    }
};

using Frontier = std::priority_queue<Candidate>;

void expand(Frontier& frontier, const Probabilities& probs, Index branching,
            Index parent, Index depth, Mass parent_mass) {
    const auto& row = probs[depth - 1];
    for (Index rank = 0; rank < branching; ++rank) {
        frontier.push({{parent, depth, rank}, parent_mass * row[rank]});
    }
}

DraftTree greedy_tree(const Probabilities& probs, Index budget, Index depth, Index branching) {
    Frontier frontier;
    expand(frontier, probs, branching, no_parent, 1, 1);
    DraftTree result;
    while (!frontier.empty() && result.size() < budget) {
        const auto best = frontier.top();
        frontier.pop();
        result.push_back(best.node);
        if (best.node.depth < depth && result.size() < budget) {
            expand(frontier, probs, branching, result.size() - 1,
                   best.node.depth + 1, best.mass);
        }
    }
    return result;
}

struct Level {
    // Parent indices are local to the previous level until reconstruction.
    std::vector<Candidate> nodes;
    std::vector<Index> parents_needed{0};
    std::vector<Index> chosen_width;
};

// Each level is sorted by path mass. Multiplication by the same next row
// preserves coordinatewise dominance, so discarded paths cannot improve a
// feasible solution. At depth d, at least d-1 slots are needed for ancestors.
std::vector<Level> capped_levels(const Probabilities& probs, Index budget,
                                 Index branching, std::span<const Index> caps) {
    std::vector<Level> levels;
    for (Index d = 0; d < std::min(caps.size(), budget) && caps[d] != 0; ++d) {
        Frontier frontier;
        if (d == 0) {
            expand(frontier, probs, branching, no_parent, 1, 1);
        } else {
            const auto& prev = levels.back().nodes;
            for (Index parent = 0; parent < prev.size(); ++parent) {
                expand(frontier, probs, branching, parent, d + 1, prev[parent].mass);
            }
        }
        auto& level = levels.emplace_back();
        const auto limit = std::min({caps[d], budget - d, frontier.size()});
        for (Index j = 0; j < limit; ++j) {
            const auto best = frontier.top();
            frontier.pop();
            level.nodes.push_back(best);
            const Index need = d == 0 ? 0 : best.node.parent_index + 1;
            level.parents_needed.push_back(std::max(level.parents_needed.back(), need));
        }
    }
    return levels;
}

DraftTree capped_tree(const Probabilities& probs, Index budget, Index branching,
                      std::span<const Index> caps) {
    auto levels = capped_levels(probs, budget, branching, caps);
    Index target = 0;
    for (const auto& level : levels) {
        target += std::min(budget - target, level.nodes.size());
    }

    // There is an optimum consisting of level prefixes: the target largest
    // masses in the retained tree, breaking ties shallow-first, are closed
    // under ancestry. DP explicitly enforces the parents required by a prefix.
    // best[b,w] uses exactly b nodes so far and at least w at this level.
    constexpr Mass unreachable = -1;
    std::vector<Mass> previous(target + 1, unreachable);
    previous[0] = 0;
    Index previous_stride = 1;
    for (auto& level : levels) {
        const Index stride = level.nodes.size() + 1;
        if (target + 1 > std::vector<Mass>().max_size() / stride) {
            throw std::length_error("capped tree DP table too large");
        }
        std::vector<Mass> prefix(stride, 0);
        for (Index w = 1; w < stride; ++w) {
            prefix[w] = prefix[w - 1] + level.nodes[w - 1].mass;
        }
        std::vector<Mass> best((target + 1) * stride, unreachable);
        level.chosen_width.resize(best.size());
        for (Index b = 0; b <= target; ++b) {
            Mass score = unreachable;
            Index chosen = 0;
            for (Index w = std::min(b + 1, stride); w-- > 0;) {
                const Index need = level.parents_needed[w];
                const Mass prior = previous[(b - w) * previous_stride + need];
                if (prior != unreachable && prior + prefix[w] >= score) {
                    score = prior + prefix[w];
                    chosen = w;
                }
                best[b * stride + w] = score;
                level.chosen_width[b * stride + w] = chosen;
            }
        }
        previous.swap(best);
        previous_stride = stride;
    }

    Index remaining = target;
    Index needed = 0;
    for (auto it = levels.rbegin(); it != levels.rend(); ++it) {
        const Index stride = it->nodes.size() + 1;
        const Index width = it->chosen_width[remaining * stride + needed];
        needed = it->parents_needed[width];
        remaining -= width;
        it->nodes.resize(width);
    }

    DraftTree result;
    result.reserve(target);
    Index parent_offset = 0;
    for (const auto& level : levels) {
        const Index start = result.size();
        for (const auto& candidate : level.nodes) {
            auto node = candidate.node;
            if (node.parent_index != no_parent) {
                node.parent_index += parent_offset;
            }
            result.push_back(node);
        }
        parent_offset = start;
    }
    return result;
}

bool mask_fits(Index n, std::span<std::uint64_t> mask) noexcept {
    return n == 0 || mask_words_per_row(n) <= mask.size() / n;
}

void write_mask(std::span<const Index> parents, std::span<std::uint64_t> mask) noexcept {
    const Index stride = mask_words_per_row(parents.size());
    for (Index i = 0; i < parents.size(); ++i) {
        auto* row = mask.data() + i * stride;
        if (parents[i] == no_parent) {
            std::fill_n(row, stride, std::uint64_t{0});
        } else {
            std::copy_n(mask.data() + parents[i] * stride, stride, row);
        }
        row[i / 64] |= std::uint64_t{1} << (i % 64);
    }
}

} // namespace

DraftTree build_optimal_draft_tree(const Probabilities& probs, Index node_budget,
                                   Index max_depth, Index max_branching,
                                   std::span<const Index> depth_caps) {
    if (!depth_caps.empty() && depth_caps.size() != max_depth) {
        throw std::invalid_argument("one hardware cap required per draft level");
    }
    if (node_budget == 0 || max_depth == 0 || max_branching == 0) {
        return {};
    }
    if (probs.size() < max_depth) {
        throw std::invalid_argument("too few probability rows");
    }
    for (Index d = 0; d < max_depth; ++d) {
        const auto& row = probs[d];
        if (row.size() < max_branching ||
            !std::ranges::all_of(std::span(row).first(max_branching), valid_probability)) {
            throw std::invalid_argument("missing or invalid rank probability");
        }
    }
    if (depth_caps.empty()) {
        return greedy_tree(probs, node_budget, max_depth, max_branching);
    }
    return capped_tree(probs, node_budget, max_branching, depth_caps);
}

double expected_accepted_tokens(std::span<const Node> tree, const Probabilities& probs) {
    std::vector<Index> order(tree.size());
    std::iota(order.begin(), order.end(), Index{0});
    std::ranges::sort(order, {}, [&](Index i) {
        const auto& node = tree[i];
        return std::tuple{node.depth, node.parent_index, node.rank_choice};
    });

    std::vector<Mass> path(tree.size());
    Mass total = 1;
    Index previous = no_parent;
    for (const Index i : order) {
        const auto& node = tree[i];
        if (!valid_links(tree, node) || node.depth > probs.size() ||
            node.rank_choice >= probs[node.depth - 1].size() ||
            (previous != no_parent && tree[previous] == node)) {
            throw std::invalid_argument("invalid draft path or duplicate child rank");
        }
        const double p = probs[node.depth - 1][node.rank_choice];
        if (!valid_probability(p)) {
            throw std::invalid_argument("invalid rank probability");
        }
        path[i] = node.parent_index == no_parent ? p : path[node.parent_index] * p;
        total += path[i];
        previous = i;
    }
    return static_cast<double>(total);
}

bool build_causal_mask(std::span<const Index> parent_index,
                       std::span<std::uint64_t> mask) noexcept {
    if (!mask_fits(parent_index.size(), mask)) {
        return false;
    }
    for (Index i = 0; i < parent_index.size(); ++i) {
        if (parent_index[i] != no_parent && parent_index[i] >= i) {
            return false;
        }
    }
    write_mask(parent_index, mask);
    return true;
}

bool flatten_draft_tree(std::span<const Node> tree, FlatTreeBuffers out) noexcept {
    const Index n = tree.size();
    if (out.parent_index.size() < n || out.depth.size() < n || out.rank_choice.size() < n ||
        !mask_fits(n, out.ancestor_mask)) {
        return false;
    }
    for (const auto& node : tree) {
        if (!valid_links(tree, node) || node.depth > out.fanout_by_depth.size()) {
            return false;
        }
    }

    // Stable counting sort. Reuse depth for old-to-new indices and fanout
    // for insertion cursors, then recover both outputs from the end offsets.
    auto ends = out.fanout_by_depth;
    std::ranges::fill(ends, 0);
    for (const auto& node : tree) {
        ++ends[node.depth - 1];
    }
    Index offset = 0;
    for (auto& count : ends) {
        const Index width = count;
        count = offset;
        offset += width;
    }
    for (Index i = 0; i < n; ++i) {
        out.depth[i] = ends[tree[i].depth - 1]++;
    }
    for (Index i = 0; i < n; ++i) {
        const Index j = out.depth[i];
        const Index parent = tree[i].parent_index;
        out.parent_index[j] = parent == no_parent ? no_parent : out.depth[parent];
        out.rank_choice[j] = tree[i].rank_choice;
    }
    Index start = 0;
    for (Index d = 0; d < ends.size(); ++d) {
        const Index end = ends[d];
        ends[d] = end - start;
        for (Index i = start; i < end; ++i) {
            out.depth[i] = d + 1;
        }
        start = end;
    }
    write_mask(out.parent_index.first(n), out.ancestor_mask);
    return true;
}

} // namespace spec_medusa
