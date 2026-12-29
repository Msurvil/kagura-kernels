#include "check.hpp"

#include <draft_tree/presets.hpp>

#include <array>
#include <limits>

int main() {
    using namespace draft_tree;
    constexpr Position last = std::numeric_limits<Position>::max();
    constexpr Position first = std::numeric_limits<Position>::min();
    constexpr Token low = std::numeric_limits<Token>::min();
    constexpr Token high = std::numeric_limits<Token>::max();
    Tree tree;
    const Token root[]{low};
    const Token prediction[]{high};
    CHECK(presets::chain(tree, root, last) == Error::none);
    CHECK(test::matches(tree.position_ids(), {last}));
    CHECK(test::matches(tree.causal_mask(), {1}));
    const auto one = tree.extract_accepted_path(prediction, {}, low);
    CHECK(one.error == Error::none && one.count == 1);
    CHECK(one.accepted_tokens[0] == low && one.bonus_token == high);

    std::array<Token, max_nodes> tokens{};
    std::array<Token, max_nodes> targets{};
    for (std::size_t i = 0; i < max_nodes; ++i) {
        tokens[i] = static_cast<Token>(i);
        targets[i] = static_cast<Token>(i + 1);
    }
    CHECK(presets::chain(tree, tokens, last - 63) == Error::none);
    CHECK(tree.position_ids()[63] == last && tree.depths()[63] == 63);
    CHECK(tree.causal_mask()[63] == std::numeric_limits<std::uint64_t>::max());
    CHECK(tree.parent_chain(63).size() == 64);
    CHECK(tree.parent_chain(64).empty());
    std::array<bool, max_nodes * max_nodes> visible{};
    std::array<float, max_nodes * max_nodes> bias{};
    CHECK(tree.expand_mask(visible) == Error::none);
    CHECK(tree.expand_additive_mask(bias) == Error::none);
    const auto full = tree.extract_accepted_path(targets);
    CHECK(full.error == Error::none && full.count == 64 && full.bonus_token == 64);
    for (std::size_t i = 0; i < max_nodes; ++i) {
        CHECK(tree.parent_chain(63)[i] == i);
        CHECK(full.accepted_node_ids[i] == i && full.kv_gather_indices[i] == i);
        CHECK(full.accepted_tokens[i] == tokens[i]);
        for (std::size_t j = 0; j < max_nodes; ++j) {
            CHECK(visible[i * max_nodes + j] == (j <= i));
            CHECK(bias[i * max_nodes + j] == (j <= i ? 0.0f : -std::numeric_limits<float>::infinity()));
        }
    }
    CHECK(presets::chain(tree, tokens, last - 62) == Error::position_overflow);

    std::array<Parent, max_nodes> star{};
    star[0] = -1;
    CHECK(tree.build(star, tokens, first) == Error::none);
    CHECK(tree.position_ids()[63] == first + 1);
    CHECK(tree.causal_mask()[63] == ((std::uint64_t{1} << 63) | 1));
    CHECK(test::matches(tree.parent_chain(63), {0, 63}));
    targets[0] = 63;
    const auto wide = tree.extract_accepted_path(targets);
    CHECK(wide.count == 2 && wide.accepted_node_ids[1] == 63 && wide.bonus_token == 64);
}
