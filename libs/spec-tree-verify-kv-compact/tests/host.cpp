#include "spec_tree_kv/spec_tree_kv.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <numeric>
#include <string_view>

using namespace spec_tree_kv;

namespace {

void masks() {
    Tree tree;
    Philox random(394);
    for (int iteration = 0; iteration < 2048; ++iteration) {
        std::array<NodeId, max_nodes> ids{};
        std::iota(ids.begin(), ids.end(), NodeId{0});
        for (std::size_t i = ids.size(); i > 1; --i) {
            std::swap(ids[i - 1], ids[random.next() % i]);
        }
        std::array<Node, max_nodes> nodes{};
        std::array<unsigned, max_nodes> depth{};
        bool reaches[max_nodes][max_nodes]{};
        for (std::size_t i = 0; i < ids.size(); ++i) {
            auto parent = i == 0 ? prefix : ids[random.next() % i];
            if (parent != prefix && (depth[parent] == max_depth || random.next() % 5 == 0)) {
                parent = prefix;
            }
            const auto id = ids[i];
            depth[id] = parent == prefix ? 1 : depth[parent] + 1;
            nodes[id] = {parent, random.next()};
            reaches[id][id] = true;
            if (parent != prefix) {
                reaches[id][parent] = true;
            }
        }
        CHECK(tree.assign(nodes) == Status::ok);
        // Independent transitive closure of direct edges.
        for (NodeId k : ids) {
            for (NodeId i : ids) {
                for (NodeId j : ids) {
                    reaches[i][j] |= reaches[i][k] && reaches[k][j];
                }
            }
        }
        for (NodeId i : ids) {
            CHECK(tree.depth(i) == depth[i]);
            CHECK(bool(tree.children(prefix) & (1u << i)) == (nodes[i].parent == prefix));
            for (NodeId j : ids) {
                CHECK(bool(tree.ancestors(i) & (1u << j)) == reaches[i][j]);
                CHECK(bool(tree.children(j) & (1u << i)) == (nodes[i].parent == j));
            }
        }
    }
    std::array<Node, max_nodes> wide{};
    wide.fill({prefix, 0});
    CHECK(tree.assign(wide) == Status::ok);
    CHECK(tree.children(prefix) == 0xffff);
    CHECK(tree.ancestors(15) == 0x8000);
}

void invalid_tree() {
    Tree tree;
    CHECK(tree.assign(std::array{Node{prefix, 7}}) == Status::ok);
    CHECK(tree.assign(std::array<Node, 17>{}) == Status::invalid_tree);
    CHECK(tree.assign(std::array{Node{0, 0}}) == Status::invalid_tree);
    CHECK(tree.assign(std::array{Node{1, 0}, Node{0, 1}}) == Status::invalid_tree);
    CHECK(tree.assign(std::array{Node{254, 0}}) == Status::invalid_tree);
    const Node deep[]{{prefix, 0}, {0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}};
    CHECK(tree.assign(deep) == Status::invalid_tree);
    CHECK(tree.size() == 1 && tree.node(0).token == 7);
    CHECK(tree.assign(std::span{deep}.first(6)) == Status::ok);
    CHECK(tree.depth(5) == 6 && tree.ancestors(5) == 63);
    CHECK(tree.assign({}) == Status::ok && tree.children(prefix) == 0);
}

void greedy() {
    Tree tree;
    Verification result;
    const Token only[]{9};
    CHECK(verify_greedy(tree, only, result) == Status::ok);
    CHECK(result.length == 0 && result.next_token == 9);
    // Equal first tokens. The second branch extends through a reverse-index chain.
    const Node nodes[]{{prefix, 2}, {prefix, 2}, {3, 7}, {4, 6}, {5, 5},
                       {6, 4}, {1, 3}, {0, 3}, {prefix, 8}, {8, 9}};
    CHECK(tree.assign(nodes) == Status::ok);
    Token argmax[]{2, 3, 3, 11, 7, 6, 5, 4, 4, 9, 1};
    CHECK(verify_greedy(tree, argmax, result) == Status::ok);
    const NodeId expected[]{1, 6, 5, 4, 3, 2};
    CHECK(std::ranges::equal(result.path(), expected) && result.next_token == 11);
    argmax[row(6)] = 19;
    CHECK(verify_greedy(tree, argmax, result) == Status::ok);
    CHECK(result.length == 2 && result.accepted[1] == 6 && result.next_token == 19);
    argmax[0] = 8;
    CHECK(verify_greedy(tree, argmax, result) == Status::ok);
    CHECK(result.length == 2 && result.accepted[1] == 9 && result.next_token == 1);
    argmax[0] = 42;
    CHECK(verify_greedy(tree, argmax, result) == Status::ok);
    CHECK(result.length == 0 && result.next_token == 42);
    CHECK(verify_greedy(tree, only, result) == Status::invalid_shape);
}

} // namespace

void philox();
void rejection();
void distributions();
void monte_carlo();
void conditional_sampling();
void kv_rollback();
void kv_permutations();
void kv_invalid();
void end_to_end();

int main(int argc, char** argv) {
    const struct Case {
        std::string_view name;
        void (*run)();
    } cases[]{
        {"masks", masks}, {"invalid_tree", invalid_tree}, {"greedy", greedy},
        {"philox", philox}, {"rejection", rejection}, {"distributions", distributions},
        {"monte_carlo", monte_carlo}, {"kv_rollback", kv_rollback},
        {"conditional_sampling", conditional_sampling},
        {"kv_permutations", kv_permutations}, {"kv_invalid", kv_invalid},
        {"end_to_end", end_to_end}
    };
    for (const auto& test : cases) {
        if (argc == 2 && argv[1] == test.name) {
            test.run();
            return 0;
        }
    }
    return 2;
}
