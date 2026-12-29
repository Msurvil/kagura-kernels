// SPDX-License-Identifier: MIT
#include <spec_draft_verify_tree/spec_draft_verify_tree.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace spec_verify {
namespace {

constexpr std::size_t index_of(NodeId id) noexcept {
    return static_cast<std::size_t>(id);
}

Status validate(const DraftTree& tree, std::size_t vocab, std::size_t elements,
                Path out) noexcept {
    if (tree.size() == 0) {
        return Status::invalid_tree;
    }
    if (vocab == 0 || vocab > index_of(std::numeric_limits<TokenId>::max()) ||
        elements / vocab != tree.size() || elements % vocab != 0) {
        return Status::invalid_shape;
    }
    if (out.nodes.size() < tree.size() - 1 || out.tokens.size() < tree.size()) {
        return Status::buffer_too_small;
    }
    for (std::size_t i = 0; i < tree.size(); ++i) {
        if (i != index_of(tree.root()) && index_of(tree.token_id()[i]) >= vocab) {
            return Status::invalid_token;
        }
    }
    return Status::ok;
}

Result finish(const DraftTree& tree, NodeId end, TokenId bonus, Path out) noexcept {
    const auto accepted = index_of(tree.depth()[index_of(end)]);
    out.tokens[accepted] = bonus;
    for (auto i = accepted; i > 0; --i) {
        out.nodes[i - 1] = end;
        out.tokens[i - 1] = tree.token_id()[index_of(end)];
        end = tree.parent_id()[index_of(end)];
    }
    return {Status::ok, accepted, bonus};
}

TokenId argmax(std::span<const float> logits) noexcept {
    float best = -std::numeric_limits<float>::infinity();
    TokenId token = -1;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const auto score = logits[i];
        if (score <= best) {
            continue;
        }
        if (std::isnan(score)) {
            return -1;
        }
        best = score;
        token = static_cast<TokenId>(i);
    }
    return token;
}

NodeId matching_sibling(const DraftTree& tree, NodeId child, TokenId token) noexcept {
    while (child != no_node && tree.token_id()[index_of(child)] != token) {
        child = tree.next_sibling(child);
    }
    return child;
}

// Return a negative sentinel for malformed rows. A zero proposal mass is
// handled separately as a missing draft, while a target must have mass.
double mass(std::span<const double> weights) noexcept {
    double total = 0;
    for (const auto weight : weights) {
        if (!(weight >= 0)) {
            return -1;
        }
        total += weight;
    }
    return std::isfinite(total) ? total : -1;
}

TokenId draw(std::span<const double> weights, double total, Philox& random) noexcept {
    const auto u = random.uniform();
    double cumulative = 0;
    TokenId last = -1;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        if (weights[i] > 0) {
            last = static_cast<TokenId>(i);
            cumulative += weights[i];
            if (u < cumulative / total) {
                break;
            }
        }
    }
    return last;  // Roundoff at the upper boundary stays in the support.
}

}  // namespace

Result verify_greedy(const DraftTree& tree, std::size_t vocab,
                     std::span<const float> target_logits, Path out) noexcept {
    const auto status = validate(tree, vocab, target_logits.size(), out);
    if (status != Status::ok) {
        return {status};
    }

    NodeId current = tree.root();
    NodeId best = current;
    TokenId bonus = -1;
    for (;;) {
        const auto scores = target_logits.subspan(index_of(current) * vocab, vocab);
        const auto token = argmax(scores);
        if (token < 0) {
            return {Status::invalid_logits};
        }
        if (bonus < 0 || tree.depth()[index_of(current)] > tree.depth()[index_of(best)]) {
            best = current;
            bonus = token;
        }

        // Depth-first traversal of matching edges only. When backtracking,
        // the accepted child already encodes its parent's argmax. This also
        // handles duplicate proposals without a stack or a second logits scan.
        auto next = matching_sibling(tree, tree.first_child(current), token);
        while (next == no_node) {
            if (current == tree.root()) {
                return finish(tree, best, bonus, out);
            }
            next = matching_sibling(tree, tree.next_sibling(current),
                                    tree.token_id()[index_of(current)]);
            current = tree.parent_id()[index_of(current)];
        }
        current = next;
    }
}

Result verify_stochastic(const DraftTree& tree, std::size_t vocab,
                         std::span<const double> target,
                         std::span<const double> proposals,
                         Philox& random, std::span<double> scratch, Path out) noexcept {
    const auto status = validate(tree, vocab, target.size(), out);
    if (status != Status::ok) {
        return {status};
    }
    const bool fixed = proposals.empty();
    if (!fixed && proposals.size() != target.size()) {
        return {Status::invalid_shape};
    }
    if (scratch.size() < vocab) {
        return {Status::buffer_too_small};
    }

    NodeId current = tree.root();
    for (;;) {
        // Keep an unnormalized view. Accepted edges need only two scalar
        // probabilities, so we materialize a new row only on rejection.
        auto remaining = target.subspan(index_of(current) * vocab, vocab);
        double total = mass(remaining);
        if (total <= 0) {
            return {Status::invalid_distribution};
        }

        NodeId accepted = no_node;
        for (auto child = tree.first_child(current); child != no_node;
             child = tree.next_sibling(child)) {
            const auto x = index_of(tree.token_id()[index_of(child)]);
            const auto q = fixed ? std::span<const double>{}
                                 : proposals.subspan(index_of(child) * vocab, vocab);
            const double q_sum = fixed ? 1.0 : mass(q);
            if (q_sum < 0) {
                return {Status::invalid_distribution};
            }
            const double q_x = fixed ? 1.0 : (q_sum > 0 ? q[x] / q_sum : 0.0);
            if (q_x == 0) {
                break;  // No usable proposal. Draw directly from the current law.
            }
            const double p_x = remaining[x] / total;
            if (p_x >= q_x || random.uniform() < p_x / q_x) {
                accepted = child;
                break;
            }

            // Conditioning on rejection replaces the target for the next
            // sibling. For a point proposal only its own token loses mass.
            double next_total = 0;
            for (std::size_t i = 0; i < vocab; ++i) {
                const auto weight = fixed ? (i == x ? 0.0 : remaining[i])
                    : std::max(0.0, remaining[i] / total - q[i] / q_sum);
                scratch[i] = weight;
                next_total += weight;
            }
            if (next_total <= 0) {
                return {Status::invalid_distribution};
            }
            remaining = scratch.first(vocab);
            total = next_total;
        }
        if (accepted == no_node) {
            return finish(tree, current, draw(remaining, total, random), out);
        }
        current = accepted;
    }
}

}  // namespace spec_verify
