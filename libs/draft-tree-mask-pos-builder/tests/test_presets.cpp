#include "check.hpp"

#include <draft_tree/presets.hpp>

#include <array>

int main() {
    using namespace draft_tree;
    Tree tree;
    CHECK(presets::chain(tree) == Error::none);
    CHECK(test::matches(tree.tokens(), {0, 1, 2, 3, 4}));
    CHECK(test::matches(tree.parents(), {-1, 0, 1, 2, 3}));
    CHECK(test::matches(tree.causal_mask(), {1, 3, 7, 15, 31}));
    CHECK(presets::chain(tree, {}) == Error::invalid_size);

    const Token level_order[]{1, 2, 3, 4, 5, 6, 7, 8};
    CHECK(presets::binary(tree, level_order, 20) == Error::none);
    CHECK(test::matches(tree.parents(), {-1, 0, 0, 1, 1, 2, 2, 3}));
    CHECK(test::matches(tree.position_ids(), {20, 21, 21, 22, 22, 22, 22, 23}));
    CHECK(test::matches(tree.parent_chain(7), {0, 1, 3, 7}));
    const std::array<Token, 65> oversized{};
    CHECK(presets::binary(tree, oversized) == Error::invalid_size);

    const Token first[]{11, 12};
    const Token second[]{21, 22, 23};
    const Token third[]{31};
    const presets::Head heads[]{first, second, third};
    CHECK(presets::medusa(tree, 1, heads, 60) == Error::none);
    CHECK(test::matches(tree.parents(), {-1, 0, 0, 1, 1, 1, 2, 2, 2, 3, 4, 5, 6, 7, 8}));
    CHECK(test::matches(tree.tokens(), {1, 11, 12, 21, 22, 23, 21, 22, 23, 31, 31, 31, 31, 31, 31}));
    CHECK(test::matches(tree.parent_chain(13), {0, 2, 7, 13}));
    CHECK(tree.position_ids()[13] == 63);
    CHECK(presets::medusa(tree, 1, {}) == Error::none);
    CHECK(test::matches(tree.tokens(), {1}));
    const presets::Head empty[]{first, {}};
    CHECK(presets::medusa(tree, 2, empty) == Error::invalid_size);
    const presets::Head large[]{second, second, second, second};
    CHECK(presets::medusa(tree, 2, large) == Error::invalid_size);
    CHECK(test::matches(tree.tokens(), {1}));
    const presets::Head limit[]{std::span{oversized}.first(63)};
    CHECK(presets::medusa(tree, 2, limit) == Error::none && tree.size() == 64);
}
