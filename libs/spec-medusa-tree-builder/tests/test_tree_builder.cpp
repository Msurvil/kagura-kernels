// SPDX-License-Identifier: MIT
#include <spec_medusa_tree_builder/tree_builder.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using namespace spec_medusa;
using Index = std::size_t;
using Caps = std::span<const Index>;

void check(bool ok, const char* expression, int line) {
    if (!ok) {
        throw std::runtime_error("line " + std::to_string(line) + " failed: " + expression);
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

void near(double actual, double expected) {
    CHECK(std::abs(actual - expected) <= 1e-12 * std::max(1.0, std::abs(expected)));
}

template<class F>
void invalid(F operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected std::invalid_argument");
}

// Check returned links, constraints and score independently by walking each path.
double verify(const DraftTree& tree, const Probabilities& probs, Index budget,
              Index depth, Index k, Caps caps = {}) {
    std::vector<Index> counts(depth);
    double sum = 1;
    CHECK(tree.size() <= budget);
    for (Index i = 0; i < tree.size(); ++i) {
        const auto& node = tree[i];
        CHECK(node.depth >= 1 && node.depth <= depth);
        CHECK(node.rank_choice < k);
        CHECK(node.parent_index == no_parent || node.parent_index < i);
        CHECK(node.depth == (node.parent_index == no_parent ? 1 : tree[node.parent_index].depth + 1));
        for (Index j = 0; j < i; ++j) {
            CHECK(node.parent_index != tree[j].parent_index ||
                  node.rank_choice != tree[j].rank_choice);
        }
        ++counts[node.depth - 1];
        double path = 1;
        for (Index j = i; j != no_parent; j = tree[j].parent_index) {
            path *= probs[tree[j].depth - 1][tree[j].rank_choice];
        }
        sum += path;
    }
    for (Index d = 0; d < caps.size(); ++d) {
        CHECK(counts[d] <= caps[d]);
    }
    near(expected_accepted_tokens(tree, probs), sum);
    return sum;
}

constexpr Index limit = 10;

struct Enumeration {
    std::array<double, limit + 1> maximum{};
    std::array<Index, limit + 1> count{};
};

// Number child slots in breadth-first parent order, rank within parent. Choosing
// increasing slots enumerates each rank-labelled tree once, including gaps,
// without assuming that the best paths or child ranks form prefixes.
Enumeration brute_force(const Probabilities& probs, Index k, Caps caps) {
    Enumeration result;
    std::array<double, limit + 1> mass{1};
    std::array<Index, limit + 1> depth{};
    std::array<Index, limit> widths{};
    const auto visit = [&](auto&& self, Index n, Index next, double score) -> void {
        ++result.count[n];
        result.maximum[n] = std::max(result.maximum[n], score);
        if (n == limit) {
            return;
        }
        for (Index slot = next; slot < (n + 1) * k; ++slot) {
            const Index parent = slot / k;
            const Index d = depth[parent];
            if (d >= probs.size() || (!caps.empty() && widths[d] >= caps[d])) {
                continue;
            }
            ++widths[d];
            mass[n + 1] = mass[parent] * probs[d][slot % k];
            depth[n + 1] = d + 1;
            self(self, n + 1, slot + 1, score + mass[n + 1]);
            --widths[d];
        }
    };
    visit(visit, 0, 0, 1);
    return result;
}

Enumeration compare_all(const Probabilities& probs, Index k, Caps caps = {}) {
    const auto all = brute_force(probs, k, caps);
    const std::vector<Index> loose(probs.size(), limit);
    Index feasible = 0;
    for (Index budget = 0; budget <= limit; ++budget) {
        if (all.count[budget] != 0) {
            feasible = budget;
        }
        const auto tree = build_optimal_draft_tree(probs, budget, probs.size(), k, caps);
        CHECK(tree.size() == feasible);
        near(verify(tree, probs, budget, probs.size(), k, caps), all.maximum[feasible]);
        if (caps.empty()) {
            const auto dp = build_optimal_draft_tree(probs, budget, probs.size(), k, loose);
            CHECK(dp.size() == feasible);
            near(verify(dp, probs, budget, probs.size(), k, loose), all.maximum[feasible]);
        }
    }
    return all;
}

void exhaustive() {
    Probabilities binary;
    for (Index d = 0; d < limit; ++d) {
        const double p = 0.73 - 0.04 * static_cast<double>(d);
        binary.push_back({p, 0.85 - p});
    }
    const auto all = compare_all(binary, 2);
    constexpr std::array<Index, 11> catalan{
        1, 2, 5, 14, 42, 132, 429, 1430, 4862, 16796, 58786};
    CHECK(all.count == catalan);
    compare_all(binary, 2, std::array<Index, 10>{1, 2, 1, 2, 3, 1, 2, 2, 3, 1});
    compare_all(Probabilities(limit, {0.5, 0.5}), 2);
    compare_all(Probabilities(limit, {0, 0}), 2);
    compare_all(Probabilities(limit, {0, 1}), 2);
    // Exercise every possible width cap for each level of a full depth-3 tree.
    const Probabilities small{{0.23, 0.69}, {0.71, 0.19}, {0.27, 0.53}};
    for (Index a = 0; a <= 2; ++a) {
        for (Index b = 0; b <= 4; ++b) {
            for (Index c = 0; c <= 8; ++c) {
                compare_all(small, 2, std::array<Index, 3>{a, b, c});
            }
        }
    }
    const Probabilities ternary{{0.09, 0.64, 0.19}, {0.55, 0.12, 0.26},
                                {0.13, 0.14, 0.57}, {0.01, 0.95, 0.03}};
    const auto three = compare_all(ternary, 3);
    compare_all(ternary, 3, std::array<Index, 4>{2, 3, 2, 4});
    compare_all(ternary, 3, std::array<Index, 4>{3, 1, 3, 1});
    compare_all(ternary, 3, std::array<Index, 4>{2, 0, 2, 4});
    compare_all({{0.3, 0.3, 0.1, 0.2}, {0.1, 0.1, 0.1, 0.4}}, 4);
    std::cout << "N=10 binary trees " << all.count[10]
              << ", ternary trees (D=4) " << three.count[10] << '\n';
}

DraftTree uniform_tree(Index n, Index arity) {
    DraftTree result;
    for (Index i = 0; i < n; ++i) {
        const Index parent = i < arity ? no_parent : i / arity - 1;
        const Index depth = parent == no_parent ? 1 : result[parent].depth + 1;
        result.push_back({parent, depth, i % arity});
    }
    return result;
}

void profiles() {
    constexpr Index depth = 16;
    constexpr Index k = 4;
    const std::vector<Index> caps(depth, 8);
    for (const auto& first : Probabilities{{0.80, 0.09, 0.04, 0.02},
                                           {0.55, 0.18, 0.08, 0.04},
                                           {0.32, 0.15, 0.08, 0.05}}) {
        Probabilities probs(128, first);
        for (Index d = 1; d < probs.size(); ++d) {
            for (Index r = 0; r < k; ++r) {
                probs[d][r] = 0.97 * probs[d - 1][r];
            }
        }
        double previous = 1;
        double previous_capped = 1;
        for (Index n = 0; n <= 128; ++n) {
            const auto tree = build_optimal_draft_tree(probs, n, depth, k);
            const auto capped = build_optimal_draft_tree(probs, n, depth, k, caps);
            CHECK(tree.size() == n);
            CHECK(capped.size() == std::min(n, k + 8 * (depth - 1)));
            const double score = verify(tree, probs, n, depth, k);
            const double constrained = verify(capped, probs, n, depth, k, caps);
            CHECK(score >= previous);
            CHECK(constrained + 1e-12 >= previous_capped);
            CHECK(constrained <= score + 1e-12);
            previous = score;
            previous_capped = constrained;
            if (n == 16 || n == 32 || n == 64 || n == 128) {
                // Give the chain the full budget even beyond the optimizer's depth.
                for (Index arity : {1U, 2U, 4U}) {
                    CHECK(score > expected_accepted_tokens(uniform_tree(n, arity), probs));
                }
                const std::vector<Index> loose(depth, n);
                const auto dp = build_optimal_draft_tree(probs, n, depth, k, loose);
                near(verify(dp, probs, n, depth, k, loose), score);
            }
        }
    }
}

void check_mask(const DraftTree& tree) {
    const Index n = tree.size();
    const Index stride = mask_words_per_row(n);
    std::vector<Index> parents(n), depths(n), ranks(n), widths(n, no_parent);
    std::vector<std::uint64_t> mask(n * stride, ~std::uint64_t{0});
    CHECK(flatten_draft_tree(tree, {parents, depths, ranks, mask, widths}));
    std::vector<std::uint64_t> mask_only(mask.size());
    CHECK(build_causal_mask(parents, mask_only));
    CHECK(mask_only == mask);
    const auto visible = [&](Index i, Index j) {
        return ((mask[i * stride + j / 64] >> (j % 64)) & 1U) != 0;
    };
    std::vector<Index> counts(n);
    for (Index i = 0; i < n; ++i) {
        CHECK(parents[i] == no_parent || parents[i] < i);
        CHECK(i == 0 || depths[i - 1] <= depths[i]);
        CHECK(depths[i] == (parents[i] == no_parent ? 1 : depths[parents[i]] + 1));
        ++counts[depths[i] - 1];
        CHECK(visible(i, i));
        std::vector<bool> ancestors(n);
        for (Index j = i; j != no_parent; j = parents[j]) {
            ancestors[j] = true;
        }
        for (Index j = 0; j < n; ++j) {
            CHECK(visible(i, j) == ancestors[j]);
            if (visible(i, j)) {
                CHECK(i == j || !visible(j, i));
                for (Index k = 0; k < n; ++k) {
                    CHECK(!visible(j, k) || visible(i, k));
                }
            }
        }
        for (Index j = n; j < 64 * stride; ++j) {
            CHECK(!visible(i, j));
        }
    }
    CHECK(widths == counts);
}

void topology() {
    // Both the parent and grandparent of node 0 follow it in storage.
    const DraftTree shuffled{{3, 3, 0}, {no_parent, 1, 1}, {no_parent, 1, 0},
                             {2, 2, 1}, {1, 2, 0}};
    const Probabilities probs{{0.6, 0.3}, {0.5, 0.4}, {0.7, 0.1}};
    near(expected_accepted_tokens(shuffled, probs),
         1 + 0.3 + 0.6 + 0.6 * 0.4 + 0.3 * 0.5 + 0.6 * 0.4 * 0.7);
    std::array<Index, 5> parents{}, depths{}, ranks{}, widths{};
    std::array<std::uint64_t, 5> mask{};
    CHECK(flatten_draft_tree(shuffled, {parents, depths, ranks, mask, widths}));
    CHECK((parents == std::array<Index, 5>{no_parent, no_parent, 1, 0, 2}));
    CHECK((depths == std::array<Index, 5>{1, 1, 2, 2, 3}));
    CHECK((ranks == std::array<Index, 5>{1, 0, 1, 0, 0}));
    CHECK((widths == std::array<Index, 5>{2, 2, 1, 0, 0}));
    CHECK((mask == std::array<std::uint64_t, 5>{1, 2, 6, 9, 22}));
    check_mask(shuffled);
    for (Index n : {0U, 1U, 2U, 63U, 64U, 65U, 127U, 128U, 129U}) {
        CHECK(mask_words_per_row(n) == (n + 63) / 64);
        check_mask(uniform_tree(n, 1));
        check_mask(uniform_tree(n, 3));
    }
    const Probabilities table(16, {0.65, 0.2, 0.09, 0.04});
    check_mask(build_optimal_draft_tree(table, 128, 16, 4));
    check_mask(build_optimal_draft_tree(table, 128, 16, 4, std::vector<Index>(16, 12)));
}

void boundaries() {
    const Probabilities p{{0.1, 0.8}, {0.2, 0.7}};
    CHECK(build_optimal_draft_tree({}, 0, 1, 1).empty());
    CHECK(build_optimal_draft_tree({}, 1, 0, 1).empty());
    CHECK(build_optimal_draft_tree({}, 1, 1, 0).empty());
    CHECK(expected_accepted_tokens({}, {}) == 1);
    const auto full = build_optimal_draft_tree(p, 128, 2, 2);
    CHECK(full.size() == 6);
    near(verify(full, p, 128, 2, 2), 1 + 0.9 + 0.81);
    CHECK(build_optimal_draft_tree(p, 1, 2, 2).front().rank_choice == 1);
    CHECK(build_optimal_draft_tree(p, 8, 2, 1).size() == 2);
    CHECK(build_optimal_draft_tree(p, 8, 2, 2, std::array<Index, 2>{0, 9}).empty());
    const auto tied = Probabilities(4, {0.5, 0.5});
    CHECK(build_optimal_draft_tree(tied, 10, 4, 2) == uniform_tree(10, 2));
    invalid([&] { (void)build_optimal_draft_tree(p, 1, 3, 1); });
    invalid([&] { (void)build_optimal_draft_tree(p, 1, 1, 3); });
    invalid([&] { (void)build_optimal_draft_tree(p, 1, 2, 1, std::array<Index, 1>{1}); });
    for (double value : {-0.1, 1.1, std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
        invalid([&] { (void)build_optimal_draft_tree({{value}}, 1, 1, 1); });
        invalid([&] { (void)expected_accepted_tokens(uniform_tree(1, 1), {{value}}); });
    }
    invalid([&] { (void)expected_accepted_tokens(uniform_tree(3, 1), p); });
    invalid([&] { (void)expected_accepted_tokens(uniform_tree(3, 3), p); });
    invalid([&] { (void)expected_accepted_tokens(DraftTree(2, {no_parent, 1, 0}), p); });

    const auto tree = uniform_tree(2, 1);
    std::array<Index, 2> parents{42, 42}, depths{42, 42}, ranks{42, 42}, widths{42, 42};
    std::array<std::uint64_t, 2> mask{42, 42};
    const FlatTreeBuffers buffers{parents, depths, ranks, mask, widths};
    for (const Node bad : {Node{1, 1, 0}, Node{0, 0, 0}, Node{no_parent, 2, 0},
                           Node{0, 2, 0}, Node{3, 2, 0}, Node{1, 3, 0}}) {
        const DraftTree malformed{bad, {no_parent, 1, 1}};
        CHECK(!flatten_draft_tree(malformed, buffers));
        invalid([&] { (void)expected_accepted_tokens(malformed, p); });
    }
    for (auto field : {&FlatTreeBuffers::parent_index, &FlatTreeBuffers::depth,
                       &FlatTreeBuffers::rank_choice, &FlatTreeBuffers::fanout_by_depth}) {
        auto short_view = buffers;
        short_view.*field = (short_view.*field).first(1);
        CHECK(!flatten_draft_tree(tree, short_view));
    }
    auto short_mask = buffers;
    short_mask.ancestor_mask = short_mask.ancestor_mask.first(1);
    CHECK(!flatten_draft_tree(tree, short_mask));
    CHECK(!build_causal_mask(std::array<Index, 2>{no_parent, 0}, short_mask.ancestor_mask));
    CHECK(!build_causal_mask(std::array<Index, 2>{no_parent, 1}, mask));
    CHECK(!build_causal_mask(std::array<Index, 2>{1, no_parent}, mask));
    for (Index i = 0; i < 2; ++i) {
        CHECK(parents[i] == 42 && depths[i] == 42 && ranks[i] == 42);
        CHECK(widths[i] == 42 && mask[i] == 42);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        CHECK(argc == 2);
        const std::string_view suite(argv[1]);
        if (suite == "exhaustive") {
            exhaustive();
        } else if (suite == "profiles") {
            profiles();
        } else if (suite == "topology") {
            topology();
        } else if (suite == "boundaries") {
            boundaries();
        } else {
            throw std::invalid_argument("unknown test suite");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
