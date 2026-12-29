#include <draft_tree/presets.hpp>

#include "validation.hpp"

#include <cmath>
#include <limits>

namespace draft_tree::presets {
namespace {

Error regular(Tree& tree, std::span<const Token> tokens,
              std::size_t fanout, Position base_pos) noexcept {
    if (tokens.empty() || tokens.size() > max_nodes) {
        return Error::invalid_size;
    }
    std::array<Parent, max_nodes> parents;
    parents[0] = -1;
    for (std::size_t i = 1; i < tokens.size(); ++i) {
        parents[i] = static_cast<Parent>((i - 1) / fanout);
    }
    return tree.build(std::span{parents}.first(tokens.size()), tokens, base_pos);
}

} // namespace

Error chain(Tree& tree, std::span<const Token> tokens, Position base_pos) noexcept {
    return regular(tree, tokens, 1, base_pos);
}

Error binary(Tree& tree, std::span<const Token> tokens, Position base_pos) noexcept {
    return regular(tree, tokens, 2, base_pos);
}

Error medusa(Tree& tree, Token root, std::span<const Head> heads, Position base_pos) noexcept {
    std::array<Parent, max_nodes> parents;
    std::array<Token, max_nodes> tokens;
    parents[0] = -1;
    tokens[0] = root;
    std::size_t begin = 0;
    std::size_t count = 1;
    for (const auto head : heads) {
        const auto end = count;
        if (head.empty() || head.size() > (max_nodes - count) / (end - begin)) {
            return Error::invalid_size;
        }
        for (std::size_t p = begin; p < end; ++p) {
            for (const auto token : head) {
                parents[count] = static_cast<Parent>(p);
                tokens[count] = token;
                ++count;
            }
        }
        begin = end;
    }
    return tree.build(std::span{parents}.first(count), std::span{tokens}.first(count), base_pos);
}

Error eagle(Tree& tree, std::span<const Proposal> proposals, std::size_t top_n,
            Position base_pos) noexcept {
    const auto n = proposals.size();
    if (n > max_nodes || top_n == 0 || top_n > n) {
        return Error::invalid_size;
    }

    // Log scores keep even very unlikely paths distinguishable from zero.
    std::array<double, max_nodes> scores;
    for (std::size_t i = 0; i < n; ++i) {
        const auto parent = proposals[i].parent;
        const auto probability = proposals[i].probability;
        const auto status = detail::check_parent(i, parent, n);
        if (status != Error::none) {
            return status;
        }
        if (!(probability >= 0 && probability <= 1) || (i == 0 && probability != 1)) {
            return Error::invalid_probability;
        }
        if (i == 0) {
            scores[i] = 0;
        } else if (probability == 0) {
            scores[i] = -std::numeric_limits<double>::infinity();
        } else {
            scores[i] = scores[static_cast<std::size_t>(parent)] + std::log(probability);
        }
    }

    // A parent's score is always at least its child's. Scanning in index
    // order breaks ties in favor of ancestors, including zero-mass paths.
    std::array<bool, max_nodes> keep{};
    for (std::size_t rank = 0; rank < top_n; ++rank) {
        std::size_t best = n;
        for (std::size_t i = 0; i < n; ++i) {
            if (!keep[i] && (best == n || scores[i] > scores[best])) {
                best = i;
            }
        }
        keep[best] = true;
    }

    std::array<Parent, max_nodes> remap;
    std::array<Parent, max_nodes> parents;
    std::array<Token, max_nodes> tokens;
    std::size_t count = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (keep[i]) {
            remap[i] = static_cast<Parent>(count);
            parents[count] = i == 0 ? -1 : remap[static_cast<std::size_t>(proposals[i].parent)];
            tokens[count] = proposals[i].token;
            ++count;
        }
    }
    return tree.build(std::span{parents}.first(count), std::span{tokens}.first(count), base_pos);
}

} // namespace draft_tree::presets
