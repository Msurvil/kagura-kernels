#include "check.hpp"

#include <draft_tree/tree.hpp>

#include <array>

namespace test {

// Traverse outwards from the only root. With one parent per non-root,
// a cyclic component cannot be reached by this traversal.
bool reachable_in_order(std::span<const draft_tree::Parent> parents) {
    std::array<std::size_t, 6> queue{};
    std::size_t end = 0;
    for (std::size_t i = 0; i < parents.size(); ++i) {
        if (parents[i] == -1) {
            queue[end++] = i;
        }
    }
    if (end != 1) {
        return false;
    }
    for (std::size_t index = 0; index < end; ++index) {
        const auto node = queue[index];
        for (std::size_t i = 0; i < parents.size(); ++i) {
            if (parents[i] == static_cast<draft_tree::Parent>(node)) {
                if (i <= node) {
                    return false;
                }
                queue[end++] = i;
            }
        }
    }
    return end == parents.size();
}

} // namespace test

int main() {
    using namespace draft_tree;
    Tree tree;
    std::array<Parent, 6> parents{};
    const std::array<Token, 6> tokens{};
    std::size_t expected_count = 1;
    for (std::size_t n = 1; n <= parents.size(); ++n) {
        // Base n+1 digits encode every choice in [-1, n-1] for each parent.
        std::size_t combinations = 1;
        for (std::size_t i = 0; i < n; ++i) {
            combinations *= n + 1;
        }
        std::size_t accepted = 0;
        for (std::size_t code = 0; code < combinations; ++code) {
            auto digits = code;
            for (std::size_t i = 0; i < n; ++i) {
                parents[i] = static_cast<Parent>(digits % (n + 1)) - 1;
                digits /= n + 1;
            }
            const auto edges = std::span{parents}.first(n);
            const bool built = tree.build(edges, std::span{tokens}.first(n)) == Error::none;
            CHECK(built == test::reachable_in_order(edges));
            accepted += built ? 1u : 0u;
        }
        CHECK(accepted == expected_count); // (n - 1)! valid ordered trees
        expected_count *= n;
    }
}
