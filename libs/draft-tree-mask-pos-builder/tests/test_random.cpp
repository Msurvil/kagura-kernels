#include "check.hpp"

#include <draft_tree/tree.hpp>

#include <array>
#include <bit>
#include <random>

namespace test {
using namespace draft_tree;

struct Sample {
    std::size_t n;
    std::array<Parent, max_nodes> parents;
    std::array<Token, max_nodes> tokens;
    std::array<Token, max_nodes> targets;
    std::array<Slot, max_nodes> slots;
};

struct Branch {
    std::array<NodeId, max_nodes> ids{};
    std::size_t length = 0;
};

// Enumerate all matching branches using just the input edges and tokens.
void visit(const Sample& sample, NodeId node, Branch& current, Branch& best) {
    current.ids[current.length++] = node;
    if (current.length > best.length ||
        (current.length == best.length && node < best.ids[best.length - 1])) {
        best = current;
    }
    for (std::size_t i = 0; i < sample.n; ++i) {
        if (sample.parents[i] == node && sample.tokens[i] == sample.targets[node]) {
            test::visit(sample, static_cast<NodeId>(i), current, best);
        }
    }
    --current.length;
}

void check_path(const Sample& sample, const Tree& tree) {
    Branch current, best;
    test::visit(sample, 0, current, best);
    const auto path = tree.extract_accepted_path(std::span{sample.targets}.first(sample.n),
                                                 std::span{sample.slots}.first(sample.n));
    CHECK(path.error == Error::none && path.count == best.length);
    for (std::size_t i = 0; i < best.length; ++i) {
        const auto id = best.ids[i];
        CHECK(path.accepted_node_ids[i] == id);
        CHECK(path.accepted_tokens[i] == sample.tokens[id]);
        CHECK(path.kv_gather_indices[i] == sample.slots[id]);
    }
    CHECK(path.bonus_token == sample.targets[best.ids[best.length - 1]]);
}

void check_topology(const Sample& sample, const Tree& tree, Position base) {
    const auto masks = tree.causal_mask();
    CHECK(tree.size() == sample.n);
    for (std::size_t i = 0; i < sample.n; ++i) {
        const auto chain = tree.parent_chain(i);
        std::uint64_t expected = 0;
        std::size_t length = 0;
        for (auto p = static_cast<Parent>(i); p >= 0; p = sample.parents[static_cast<std::size_t>(p)]) {
            expected |= std::uint64_t{1} << p;
            CHECK(length < chain.size());
            CHECK(chain[chain.size() - 1 - length] == p);
            ++length;
        }
        CHECK(chain.size() == length && masks[i] == expected);
        CHECK(tree.depths()[i] == length - 1);
        CHECK(std::popcount(masks[i]) == tree.depths()[i] + 1);
        CHECK(tree.position_ids()[i] == base + static_cast<Position>(length - 1));
        for (std::size_t j = 0; j < sample.n; ++j) {
            const bool visible = ((masks[i] >> j) & 1) != 0;
            CHECK(visible == ((masks[i] & masks[j]) == masks[j]));
        }
    }
}

} // namespace test

int main() {
    using namespace draft_tree;
    std::mt19937 random(0xD12A7u);
    Tree tree;
    test::Sample sample{};
    for (std::size_t trial = 0; trial < 6400; ++trial) {
        sample.n = 1 + trial % max_nodes;
        const auto base = static_cast<Position>(random()) - 1000000000;
        for (std::size_t i = 0; i < sample.n; ++i) {
            sample.parents[i] = i == 0 ? -1 : static_cast<Parent>(random() % i);
            // A narrow vocabulary deliberately creates matching siblings.
            sample.tokens[i] = static_cast<Token>(random() % 4);
            sample.targets[i] = static_cast<Token>(random() % 5);
            sample.slots[i] = static_cast<Slot>(random());
        }
        auto parents = std::span{sample.parents}.first(sample.n);
        const auto tokens = std::span{sample.tokens}.first(sample.n);
        CHECK(tree.build(parents, tokens, base) == Error::none);
        test::check_topology(sample, tree, base);
        test::check_path(sample, tree);

        // Also guarantee a complete match to the last leaf.
        for (std::size_t i = sample.n - 1; i != 0;) {
            const auto parent = static_cast<std::size_t>(sample.parents[i]);
            sample.targets[parent] = sample.tokens[i];
            i = parent;
        }
        test::check_path(sample, tree);

        if (sample.n > 1) {
            parents.back() = -1;
            CHECK(tree.build(parents, tokens) == Error::invalid_root);
            parents.back() = static_cast<Parent>(sample.n - 1);
            CHECK(tree.build(parents, tokens) == Error::not_topological);
        }
    }
}
