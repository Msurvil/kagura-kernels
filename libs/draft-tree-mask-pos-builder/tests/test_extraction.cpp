#include "check.hpp"

#include <draft_tree/tree.hpp>

#include <array>
#include <limits>

int main() {
    using namespace draft_tree;
    Tree tree;
    // Both children match. The second branch goes one step further.
    const Parent parents[]{-1, 0, 0, 1, 2, 4, 3};
    const Token tokens[]{8, 7, 7, 5, 4, -9, 2};
    std::array<Token, 7> target{7, 5, 4, 42, -9, 99, 17};
    const Slot slots[]{40, 4, 71, 32, 1, std::numeric_limits<Slot>::max(), 9};
    CHECK(tree.build(parents, tokens) == Error::none);
    const auto best = tree.extract_accepted_path(target, slots, 8);
    CHECK(best.error == Error::none && best.count == 4 && best.bonus_token == 99);
    CHECK(test::matches(std::span{best.accepted_node_ids}.first(best.count), {0, 2, 4, 5}));
    CHECK(test::matches(std::span{best.accepted_tokens}.first(best.count), {8, 7, 4, -9}));
    CHECK(test::matches(std::span{best.kv_gather_indices}.first(best.count),
                        {40, 71, 1, std::numeric_limits<Slot>::max()}));

    // Equal depths prefer node 5 to node 6, even though 6 starts under node 1.
    target[3] = 2;
    const auto tie = tree.extract_accepted_path(target);
    CHECK(tie.count == 4 && tie.accepted_node_ids[3] == 5 && tie.bonus_token == 99);
    CHECK(test::matches(std::span{tie.kv_gather_indices}.first(tie.count), {0, 2, 4, 5}));

    // Matching descendants below a rejected edge cannot extend a path.
    target[1] = 12;
    target[2] = 13;
    const auto partial = tree.extract_accepted_path(target);
    CHECK(partial.count == 2 && partial.accepted_node_ids[1] == 1 && partial.bonus_token == 12);
    target[0] = -1;
    const auto stop = tree.extract_accepted_path(target);
    CHECK(stop.count == 1 && stop.accepted_tokens[0] == 8 && stop.bonus_token == -1);
    const auto rejected = tree.extract_accepted_path(target, slots, 0);
    CHECK(rejected.error == Error::none && rejected.count == 0 && rejected.bonus_token == 0);
}
