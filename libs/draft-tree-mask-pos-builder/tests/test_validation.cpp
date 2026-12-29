#include "check.hpp"

#include <draft_tree/tree.hpp>

#include <array>
#include <limits>

int main() {
    using namespace draft_tree;
    Tree tree;
    CHECK(tree.size() == 0);
    CHECK(tree.causal_mask().empty() && tree.parent_chain(0).empty());
    CHECK(tree.extract_accepted_path({}).error == Error::invalid_size);
    CHECK(tree.expand_mask({}) == Error::invalid_size);
    CHECK(tree.expand_additive_mask({}) == Error::invalid_size);
    CHECK(tree.build({}, {}) == Error::invalid_size);
    const Parent valid[]{-1, 0, 1, 1};
    const Token tokens[]{11, 12, 13, 14};
    CHECK(tree.build(valid, tokens, 7) == Error::none);
    CHECK(tree.build(valid, std::span{tokens}.first(3)) == Error::size_mismatch);
    const std::array<Parent, 65> oversized{};
    CHECK(tree.build(oversized, oversized) == Error::invalid_size);

    const Parent no_root[]{2, 0, 1, 0};
    const Parent late_root[]{1, -1, 1, 0};
    const Parent forest[]{-1, 0, -1, 2};
    const Parent negative[]{-1, 0, -2, 1};
    const Parent outside[]{-1, 0, 4, 2};
    const Parent self[]{-1, 0, 1, 3};
    const Parent forward[]{-1, 2, 0, 1};
    const Parent disconnected_cycle[]{-1, 0, 3, 2};
    CHECK(tree.build(no_root, tokens) == Error::invalid_root);
    CHECK(tree.build(late_root, tokens) == Error::invalid_root);
    CHECK(tree.build(forest, tokens) == Error::invalid_root);
    CHECK(tree.build(negative, tokens) == Error::invalid_parent);
    CHECK(tree.build(outside, tokens) == Error::invalid_parent);
    CHECK(tree.build(self, tokens) == Error::not_topological);
    CHECK(tree.build(forward, tokens) == Error::not_topological);
    CHECK(tree.build(disconnected_cycle, tokens) == Error::not_topological);
    CHECK(tree.build(valid, tokens, std::numeric_limits<Position>::max() - 1)
          == Error::position_overflow);

    // The last successful tree survives all validation failures above.
    CHECK(test::matches(tree.position_ids(), {7, 8, 9, 9}));
    CHECK(test::matches(tree.causal_mask(), {1, 3, 7, 11}));
    CHECK(test::matches(tree.parent_chain(3), {0, 1, 3}));
    std::array<bool, 15> visible{};
    std::array<float, 15> additive{};
    additive.fill(9.0f);
    CHECK(tree.expand_mask(visible) == Error::buffer_too_small);
    CHECK(tree.expand_additive_mask(additive) == Error::buffer_too_small);
    for (std::size_t i = 0; i < visible.size(); ++i) {
        CHECK(!visible[i] && additive[i] == 9.0f);
    }
    CHECK(tree.extract_accepted_path({}).error == Error::size_mismatch);
    const Slot short_slots[]{0, 1, 2};
    CHECK(tree.extract_accepted_path(tokens, short_slots).error == Error::size_mismatch);
}
