#include "check.hpp"

#include <draft_tree/tree.hpp>

#include <array>
#include <bit>
#include <limits>

int main() {
    using namespace draft_tree;
    // Two interleaved subtrees, with node 3 and node 5 sharing a parent.
    Parent parents[]{-1, 0, 0, 1, 2, 1, 4};
    Token tokens[]{10, 11, 12, 13, 14, 15, 16};
    Tree tree;
    CHECK(tree.build(parents, tokens, 4096) == Error::none);
    parents[1] = -1;
    tokens[0] = 0;
    CHECK(tree.size() == 7);
    CHECK(test::matches(tree.parents(), {-1, 0, 0, 1, 2, 1, 4}));
    CHECK(test::matches(tree.tokens(), {10, 11, 12, 13, 14, 15, 16}));
    CHECK(test::matches(tree.causal_mask(), {1, 3, 5, 11, 21, 35, 85}));
    CHECK(test::matches(tree.depths(), {0, 1, 1, 2, 2, 2, 3}));
    CHECK(test::matches(tree.position_offsets(), {0, 1, 1, 2, 2, 2, 3}));
    CHECK(test::matches(tree.position_ids(), {4096, 4097, 4097, 4098, 4098, 4098, 4099}));
    CHECK(test::matches(tree.parent_chain(0), {0}));
    CHECK(test::matches(tree.parent_chain(5), {0, 1, 5}));
    CHECK(test::matches(tree.parent_chain(6), {0, 2, 4, 6}));
    CHECK(tree.parent_chain(7).empty());

    std::array<bool, 50> visible{};
    std::array<float, 50> additive{};
    visible.back() = true;
    additive.back() = 99;
    CHECK(tree.expand_mask(visible) == Error::none);
    CHECK(tree.expand_additive_mask(additive) == Error::none);
    constexpr auto zero = std::bit_cast<std::uint32_t>(0.0f);
    constexpr auto blocked = std::bit_cast<std::uint32_t>(-std::numeric_limits<float>::infinity());
    for (std::size_t i = 0; i < tree.size(); ++i) {
        for (std::size_t j = 0; j < tree.size(); ++j) {
            const auto index = i * tree.size() + j;
            const bool expected = ((tree.causal_mask()[i] >> j) & 1) != 0;
            CHECK(visible[index] == expected);
            CHECK(std::bit_cast<std::uint32_t>(additive[index]) == (expected ? zero : blocked));
        }
    }
    CHECK(visible.back() && additive.back() == 99);

    // Reuse a prefix of the tree's own inputs.
    CHECK(tree.build(tree.parents().first(3), tree.tokens().first(3), -2) == Error::none);
    CHECK(test::matches(tree.position_ids(), {-2, -1, -1}));
    CHECK(test::matches(tree.tokens(), {10, 11, 12}));
    CHECK(tree.parent_chain(3).empty());
}
