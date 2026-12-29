// SPDX-License-Identifier: MIT
#include <spec_draft_verify_tree/spec_draft_verify_tree.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string_view>

namespace {

using namespace spec_verify;

#define CHECK(condition) do { if (!(condition)) { \
    std::cerr << "Failed at line " << __LINE__ << "  " #condition "\n"; \
    std::exit(EXIT_FAILURE); \
} } while (false)

template<std::size_t N>
struct Fixture {
    std::array<NodeId, N> parents{};
    std::array<TokenId, N> tokens{};
    std::array<NodeId, N * DraftTree::storage_per_node> storage{};
    std::array<NodeId, N - 1> nodes{};
    std::array<TokenId, N> emitted{};
    DraftTree tree{};

    Path path() { return {nodes, emitted}; }
    Status build(NodeId base = 0) { return tree.build(parents, tokens, storage, base); }
};

// Reverse the numbering so every parent follows its children in the input.
template<std::size_t N>
void check_mask(std::size_t fanout) {
    Fixture<N> f;
    f.parents[N - 1] = no_node;
    for (std::size_t i = 1; i < N; ++i) {
        f.parents[N - 1 - i] = static_cast<NodeId>(N - 1 - (i - 1) / fanout);
    }
    CHECK(f.build(17) == Status::ok);
    const auto& tree = f.tree;
    CHECK(tree.root() == static_cast<NodeId>(N - 1));
    std::array<bool, N> seen{};
    for (const auto node : tree.verify_indices()) {
        const auto i = static_cast<std::size_t>(node);
        CHECK(i < N && !seen[i]);
        if (node != tree.root()) {
            const auto p = static_cast<std::size_t>(f.parents[i]);
            CHECK(seen[p]);
            CHECK(tree.depth()[i] == tree.depth()[p] + 1);
        } else {
            CHECK(tree.depth()[i] == 0);
        }
        CHECK(tree.position_offset()[i] == tree.depth()[i] + 17);
        seen[i] = true;
    }
    CHECK(std::all_of(seen.begin(), seen.end(), [](bool b) { return b; }));

    constexpr auto width = (N + 63) / 64;
    std::array<std::uint64_t, width * N + 1> mask{};
    CHECK(tree.words_per_row() == width);
    CHECK(tree.build_mask(std::span{mask}.first(N * width - 1)) == Status::buffer_too_small);
    for (bool self : {false, true}) {
        mask.fill(~std::uint64_t{0});
        CHECK(tree.build_mask(mask, self) == Status::ok);
        CHECK(mask.back() == ~std::uint64_t{0});
        for (std::size_t i = 0; i < N; ++i) {
            std::array<bool, width * 64> expected{};
            auto ancestor = self ? static_cast<NodeId>(i) : f.parents[i];
            while (ancestor != no_node) {
                const auto a = static_cast<std::size_t>(ancestor);
                expected[a] = true;
                ancestor = f.parents[a];
            }
            for (std::size_t j = 0; j < expected.size(); ++j) {
                CHECK(((mask[i * width + j / 64] >> (j % 64)) & 1U) == expected[j]);
            }
        }
    }
}

void topology() {
    check_mask<1>(1);
    check_mask<4>(2);
    check_mask<64>(1);
    check_mask<65>(5);
    check_mask<130>(2);
    check_mask<256>(1);
    check_mask<256>(255);

    Fixture<6> f{{3, 0, 3, -1, 0, 2}};
    CHECK(f.build() == Status::ok);
    constexpr std::array<NodeId, 6> expected{3, 0, 2, 1, 4, 5};
    CHECK(std::ranges::equal(f.tree.verify_indices(), expected));
    CHECK(f.tree.first_child(3) == 0);
    CHECK(f.tree.next_sibling(0) == 2);
    CHECK(f.tree.next_sibling(2) == no_node);
}

void invalid() {
    Fixture<4> f{{-1, 0, 1, 2}};
    CHECK(f.build() == Status::ok);
    for (const auto parents : std::array<std::array<NodeId, 4>, 6>{{
             {-1, 2, 1, 0}, {1, 2, 3, 0}, {-1, 1, 0, 1},
             {-1, 4, 1, 0}, {-1, -1, 1, 2}, {-1, -2, 0, 1}}}) {
        f.parents = parents;
        CHECK(f.build() == Status::invalid_tree);
        CHECK(f.tree.size() == 0);
        CHECK(f.tree.build_mask({}) == Status::invalid_tree);
    }
    CHECK(f.tree.build({}, {}, {}) == Status::invalid_tree);
    CHECK(f.tree.build(f.parents, {}, f.storage) == Status::invalid_tree);
    f.parents = {-1, 0, 1, 2};
    CHECK(f.build(-1) == Status::invalid_position);
    CHECK(f.build(std::numeric_limits<NodeId>::max() - 2) == Status::invalid_position);
    CHECK(f.tree.build(f.parents, f.tokens, {}) == Status::buffer_too_small);
    f.tokens[2] = -1;
    CHECK(f.build() == Status::invalid_token);
    CHECK(verify_greedy(f.tree, 1, {}, f.path()).status == Status::invalid_tree);
    f.tokens[2] = 0;
    CHECK(f.build() == Status::ok);
    std::array<float, 4> logits{};
    CHECK(verify_greedy(f.tree, 0, logits, f.path()).status == Status::invalid_shape);
    CHECK(verify_greedy(f.tree, 2, logits, f.path()).status == Status::invalid_shape);
    CHECK(verify_greedy(f.tree, 1, logits, {{}, f.emitted}).status == Status::buffer_too_small);
    CHECK(verify_greedy(f.tree, 1, logits, {f.nodes, {}}).status == Status::buffer_too_small);
    f.tokens[1] = 1;
    CHECK(verify_greedy(f.tree, 1, logits, f.path()).status == Status::invalid_token);
    f.tokens[1] = 0;
    logits[2] = std::numeric_limits<float>::quiet_NaN();
    CHECK(verify_greedy(f.tree, 1, logits, f.path()).status == Status::invalid_logits);
    logits[2] = -std::numeric_limits<float>::infinity();
    CHECK(verify_greedy(f.tree, 1, logits, f.path()).status == Status::invalid_logits);

    Philox random(1);
    std::array<double, 4> p{1, 1, 1, 1}, q{0, 1, 1, 1}, scratch{};
    CHECK(verify_stochastic(f.tree, 1, p, q, random, {}, f.path()).status ==
          Status::buffer_too_small);
    CHECK(verify_stochastic(f.tree, 1, p, std::span{q}.first(3), random, scratch, f.path()).status ==
          Status::invalid_shape);
    for (auto bad : {-0.1, std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()}) {
        q[1] = bad;
        CHECK(verify_stochastic(f.tree, 1, p, q, random, scratch, f.path()).status ==
              Status::invalid_distribution);
        q[1] = 1;
        p[0] = bad;
        CHECK(verify_stochastic(f.tree, 1, p, q, random, scratch, f.path()).status ==
              Status::invalid_distribution);
        p[0] = 1;
    }
    p[0] = 0;
    CHECK(verify_stochastic(f.tree, 1, p, q, random, scratch, f.path()).status ==
          Status::invalid_distribution);
}

void greedy() {
    Fixture<4> f{{-1, 0, 1, 2}, {-1, 1, 2, 0}};
    CHECK(f.build() == Status::ok);
    std::array<float, 12> logits{4, 4, 0,  0, 5, 1,  1, 0, 0,  -3, -2, -1};
    auto r = verify_greedy(f.tree, 3, logits, f.path());
    CHECK(r.status == Status::ok && r.accepted == 0 && r.bonus == 0 && f.emitted[0] == 0);
    logits[0] = -std::numeric_limits<float>::infinity();
    r = verify_greedy(f.tree, 3, logits, f.path());
    CHECK(r.status == Status::ok && r.accepted == 1 && r.bonus == 1);
    CHECK(f.nodes[0] == 1 && f.emitted[0] == 1 && f.emitted[1] == 1);
    logits[5] = 6;
    r = verify_greedy(f.tree, 3, logits, f.path());
    CHECK(r.status == Status::ok && r.accepted == 3 && r.bonus == 2);
    CHECK((f.nodes == std::array<NodeId, 3>{1, 2, 3}));
    CHECK((f.emitted == std::array<TokenId, 4>{1, 2, 0, 2}));

    // Two children match token 1. The later one initially matches deeper.
    // Then both match equally far, with the smaller first ID winning.
    Fixture<7> b{{4, 4, 1, 0, -1, 4, 5}, {1, 1, 2, 2, -1, 0, 1}};
    CHECK(b.build() == Status::ok);
    std::array<float, 21> scores{0, 2, 1,  0, 0, 3,  0, 3, 2,  4, 0, 1,
                                 0, 2, 0,  0, 3, 0,  3, 0, 0};
    r = verify_greedy(b.tree, 3, scores, b.path());
    CHECK(r.status == Status::ok && r.accepted == 2 && r.bonus == 1);
    CHECK(b.nodes[0] == 1 && b.nodes[1] == 2);
    scores[2] = 3;
    r = verify_greedy(b.tree, 3, scores, b.path());
    CHECK(r.status == Status::ok && r.accepted == 2 && r.bonus == 0);
    CHECK(b.nodes[0] == 0 && b.nodes[1] == 3);
    CHECK(b.emitted[0] == 1 && b.emitted[1] == 2 && b.emitted[2] == 0);

    Fixture<1> root{{-1}, {-1}};
    CHECK(root.build() == Status::ok);
    const std::array<float, 2> single{0, 1};
    r = verify_greedy(root.tree, 2, single, root.path());
    CHECK(r.status == Status::ok && r.accepted == 0 && root.emitted[0] == 1);
}

void philox() {
    Philox zero(0);
    for (const auto word : {0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u}) {
        CHECK(zero.next_u32() == word);
    }
    Philox a(0x123456789abcdef0ULL, 1), b(0x123456789abcdef0ULL, 1);
    Philox other(0x123456789abcdef0ULL, 1ULL << 32);
    for (int i = 0; i < 1000; ++i) {
        const auto u = a.uniform();
        CHECK(u >= 0 && u < 1);
        CHECK(u == b.uniform());
        CHECK(u != other.uniform());
    }
}

void stochastic() {
    Philox random(123);
    Fixture<5> f{{2, 2, -1, 1, 3}, {0, 1, -1, 2, 0}};
    CHECK(f.build() == Status::ok);
    const std::array<double, 20> p{1, 0, 0, 0,  2, 7, 1, 0,  0, 4, 3, 3,
                                   0, 0, 0, 1,  0, 0, 1, 0};
    std::array<double, 20> q{5, 0, 3, 2,  0, 4, 0, 1,  0, 0, 0, 0,
                             2, 7, 1, 0,  1, 0, 0, 0};
    std::array<double, 4> scratch{};
    const auto run = [&] { return verify_stochastic(f.tree, 4, p, q, random, scratch, f.path()); };

    // First rejection leaves (0, .8, 0, .2). The next proposal exactly
    // matches it. Each descent starts over with a fresh target row.
    auto r = run();
    CHECK(r.status == Status::ok && r.accepted == 2 && r.bonus == 3);
    CHECK(f.nodes[0] == 1 && f.nodes[1] == 3);
    CHECK(f.emitted[0] == 1 && f.emitted[1] == 2 && f.emitted[2] == 3);
    f.tokens[4] = 3;
    q[16] = 0;
    q[19] = 1;
    r = run();
    CHECK(r.status == Status::ok && r.accepted == 3 && r.bonus == 2);
    CHECK(f.nodes[2] == 4 && f.emitted[2] == 3 && f.emitted[3] == 2);

    // An unavailable sibling cannot undo the preceding rejection.
    q[5] = 0;
    for (double remaining : {0.0, 1.0}) {
        q[7] = remaining;
        int ones = 0;
        for (int trial = 0; trial < 10000; ++trial) {
            r = run();
            CHECK(r.status == Status::ok && r.accepted == 0 && (r.bonus == 1 || r.bonus == 3));
            ones += r.bonus == 1;
        }
        CHECK(std::abs(ones - 8000) < 240);
    }

    Fixture<2> edge{{-1, 0}, {-1, 0}};
    CHECK(edge.build() == Status::ok);
    const std::array<double, 4> certain{1, 0, 0, 1};
    const std::array<double, 4> absent{};
    r = verify_stochastic(edge.tree, 2, certain, absent, random, scratch, edge.path());
    CHECK(r.status == Status::ok && r.accepted == 0 && r.bonus == 0);
    r = verify_stochastic(edge.tree, 2, certain, {}, random, scratch, edge.path());
    CHECK(r.status == Status::ok && r.accepted == 1 && r.bonus == 1);

    // Equal, nontrivial p and q always accept even the unlikely token.
    const std::array<double, 4> biased{1, 9999, 0, 1};
    const std::array<double, 4> equal{0, 0, 1, 9999};
    for (int i = 0; i < 128; ++i) {
        r = verify_stochastic(edge.tree, 2, biased, equal, random, scratch, edge.path());
        CHECK(r.status == Status::ok && r.accepted == 1 && r.bonus == 1);
    }
}

constexpr std::size_t vocab = 5;
constexpr int draws = 100000;
using Weights = std::array<double, vocab>;

// Draw the draft independently of the acceptance and bonus stream.
TokenId propose(const Weights& row, Philox& rng) {
    double sum = 0;
    for (const auto w : row) {
        sum += w;
    }
    auto u = rng.uniform() * sum;
    for (std::size_t i = 0; i < vocab; ++i) {
        u -= row[i];
        if (u < 0) {
            return static_cast<TokenId>(i);
        }
    }
    std::abort();
}

enum class Mode { single, siblings, fixed };

double chi_square(const Weights& target, const std::array<int, vocab>& counts, int size) {
    double score = 0;
    for (std::size_t i = 0; i < vocab; ++i) {
        const auto expected = size * target[i] / 100;
        const auto difference = counts[i] - expected;
        score += difference * difference / expected;
    }
    return score;
}

void empirical(Mode mode, std::string_view name) {
    constexpr Weights target{4, 14, 32, 5, 45};
    constexpr Weights draft{50, 29, 5, 16, 0};
    Fixture<3> f{{-1, 0, 0}, {-1, 0, 1}};
    // In single mode the second proposal is a child of the first, so it
    // cannot supply the first emitted token.
    if (mode == Mode::single) {
        f.parents[2] = 1;
    }
    CHECK(f.build() == Status::ok);
    std::array<double, 3 * vocab> p{}, q{};
    for (std::size_t i = 0; i < f.tree.size(); ++i) {
        std::copy(target.begin(), target.end(), p.data() + i * vocab);
    }
    std::copy(draft.begin(), draft.end(), q.data() + vocab);
    Philox proposer(42, 0), verifier(42, 1);
    Weights scratch{};
    std::array<int, vocab> counts{}, after_first{};
    int first = 0;
    int second = 0;
    for (int trial = 0; trial < draws; ++trial) {
        if (mode != Mode::fixed) {
            f.tokens[1] = propose(draft, proposer);
            Weights conditional{1, 7, 78, 4, 10};
            conditional[static_cast<std::size_t>(f.tokens[1])] = 0;
            f.tokens[2] = propose(conditional, proposer);
            std::copy(conditional.begin(), conditional.end(), q.data() + 2 * vocab);
        }
        const std::span<const double> proposals =
            mode == Mode::fixed ? std::span<const double>{} : std::span<const double>{q};
        const auto r = verify_stochastic(f.tree, vocab, p, proposals, verifier, scratch, f.path());
        CHECK(r.status == Status::ok);
        CHECK(f.emitted[0] >= 0 && static_cast<std::size_t>(f.emitted[0]) < vocab);
        ++counts[static_cast<std::size_t>(f.emitted[0])];
        if (r.accepted > 0) {
            CHECK(f.emitted[0] == f.tokens[static_cast<std::size_t>(f.nodes[0])]);
            first += f.nodes[0] == 1;
            second += f.nodes[0] == 2;
            if (f.nodes[0] == 1) {
                CHECK(f.emitted[1] >= 0 && static_cast<std::size_t>(f.emitted[1]) < vocab);
                ++after_first[static_cast<std::size_t>(f.emitted[1])];
            }
        }
    }
    CHECK(first > 0);
    const auto score = chi_square(target, counts, draws);
    const auto conditional_score = chi_square(target, after_first, first);
    std::cout << name << "  counts";
    for (const auto count : counts) {
        std::cout << ' ' << count;
    }
    std::cout << "  chi-square " << score << "  accepted by child " << first
              << ' ' << second << "  next-token chi-square " << conditional_score << '\n';
    CHECK(score < 18.467 && conditional_score < 18.467);  // 4 df, upper tail 0.001
    // Integral of min(p,q) is 0.28 for the biased draft, 0.04 for fixed token 0.
    const double rate = mode == Mode::fixed ? 0.04 : 0.28;
    CHECK(std::abs(first - draws * rate) < 6 * std::sqrt(draws * rate * (1 - rate)));
    CHECK(mode == Mode::single ? second == 0 : second > 10000);
}

void distribution() {
    empirical(Mode::single, "biased");
    empirical(Mode::siblings, "conditional siblings");
    empirical(Mode::fixed, "fixed top-k");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        return EXIT_FAILURE;
    }
    const std::string_view suite(argv[1]);
    if (suite == "topology") topology();
    else if (suite == "invalid") invalid();
    else if (suite == "greedy") greedy();
    else if (suite == "philox") philox();
    else if (suite == "stochastic") stochastic();
    else if (suite == "distribution") distribution();
    else return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
