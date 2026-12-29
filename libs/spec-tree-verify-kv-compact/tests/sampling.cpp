#include "spec_tree_kv/spec_tree_kv.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <iterator>
#include <limits>
#include <numeric>

using namespace spec_tree_kv;

void philox() {
    Philox zero(0);
    const std::uint32_t expected[]{0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8};
    for (auto word : expected) {
        CHECK(zero.next() == word);
    }
    Philox a(0x123456789abcdef0ULL, 99), b = a, other(0x123456789abcdef0ULL, 100);
    CHECK(a.next() != other.next());
    b.next();
    for (int i = 0; i < 10000; ++i) {
        const double u = a.uniform();
        CHECK(u >= 0 && u < 1 && u == b.uniform());
    }
}

void rejection() {
    Tree tree;
    Philox rng(91);
    Verification result;
    double scratch[3]{};
    const Node nodes[]{{prefix, 0}, {prefix, 1}, {1, 0}, {1, 2}};
    CHECK(tree.assign(nodes) == Status::ok);
    const double p[]{0, 3, 0,   1, 0, 0,   0, 0, 4,   0, 1, 0,   2, 0, 0};
    const double q[]{1, 0, 0,   0, 1, 0,   1, 0, 0,   0, 0, 1};
    CHECK(verify_stochastic(tree, 3, p, q, scratch, rng, result) == Status::ok);
    CHECK(result.length == 2 && result.accepted[0] == 1 && result.accepted[1] == 3);
    CHECK(result.next_token == 0);

    // Two rejections remove all mass from the first two vocabulary entries.
    const Node siblings[]{{prefix, 0}, {prefix, 1}};
    const double biased[]{9, 1, 0,  0, 1, 0};
    const double target[]{0, 1, 2,  0, 1, 0,  0, 0, 1};
    CHECK(tree.assign(siblings) == Status::ok);
    bool fallback = false;
    for (int i = 0; i < 100; ++i) {
        CHECK(verify_stochastic(tree, 3, target, biased, scratch, rng, result) == Status::ok);
        if (result.length == 0) {
            CHECK(result.next_token == 2);
            fallback = true;
        } else {
            CHECK(result.length == 1 && result.accepted[0] == 1);
        }
    }
    CHECK(fallback);
    std::array<Node, max_depth> chain{};
    std::array<double, max_depth + 1> ones{};
    ones.fill(1);
    for (NodeId i = 0; i < max_depth; ++i) {
        chain[i] = {i ? static_cast<NodeId>(i - 1) : prefix, 0};
    }
    CHECK(tree.assign(chain) == Status::ok);
    CHECK(verify_stochastic(tree, 1, ones, std::span{ones}.first(max_depth),
                            scratch, rng, result) == Status::ok);
    CHECK(result.length == max_depth && result.next_token == 0);
    CHECK(tree.assign({}) == Status::ok);
    CHECK(verify_stochastic(tree, 3, std::span{p}.first(3), {}, scratch, rng, result) == Status::ok);
    CHECK(result.length == 0 && result.next_token == 1);
}

void distributions() {
    Tree tree;
    CHECK(tree.assign(std::array{Node{prefix, 0}}) == Status::ok);
    Philox rng(166), before = rng;
    Verification result;
    result.next_token = 17;
    double scratch[2]{};
    double p[]{1, 2, 0, 1};
    double q[]{1, 0};
    const auto run = [&] { return verify_stochastic(tree, 2, p, q, scratch, rng, result); };
    CHECK(verify_stochastic(tree, 0, p, q, scratch, rng, result) == Status::invalid_shape);
    CHECK(verify_stochastic(tree, 2, p, {}, scratch, rng, result) == Status::invalid_shape);
    CHECK(verify_stochastic(tree, 2, {}, q, scratch, rng, result) == Status::invalid_shape);
    CHECK(verify_stochastic(tree, 2, p, q, {}, rng, result) == Status::invalid_shape);
    for (double bad : {-0.01, std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity()}) {
        p[0] = bad;
        CHECK(run() == Status::invalid_distribution);
        p[0] = 1;
        q[1] = bad;
        CHECK(run() == Status::invalid_distribution);
        q[1] = 0;
    }
    q[0] = 0;
    CHECK(run() == Status::invalid_distribution);
    q[1] = 1;
    CHECK(run() == Status::invalid_distribution);
    CHECK(tree.assign(std::array{Node{prefix, 2}}) == Status::ok);
    CHECK(run() == Status::invalid_distribution);
    // An error after consuming a random number must also roll back the stream.
    const Node two[]{{prefix, 0}, {prefix, 1}};
    CHECK(tree.assign(two) == Status::ok);
    const double targets[]{0, 1, 1, 0, 1, 0};
    const double proposals[]{1, 0, 0, 0};
    CHECK(verify_stochastic(tree, 2, targets, proposals, scratch, rng, result)
          == Status::invalid_distribution);
    CHECK(result.next_token == 17 && rng.next() == before.next());
}

namespace {

using Weights = std::array<double, 5>;

Token propose(const Weights& weights, Philox& rng) {
    double u = rng.uniform() * std::accumulate(weights.begin(), weights.end(), 0.0);
    for (Token i = 0; i < weights.size(); ++i) {
        u -= weights[i];
        if (u < 0) {
            return i;
        }
    }
    std::abort();
}

void sample_case(const char* name, Weights draft, bool replace, unsigned stream) {
    constexpr unsigned trials = 100000;
    constexpr Weights p{0.05, 0.15, 0.30, 0.50, 0};
    constexpr auto vocab = p.size();
    constexpr std::size_t branches = 3;
    std::array<Node, branches> nodes{};
    std::array<double, (branches + 1) * vocab> targets{};
    std::array<double, branches * vocab> proposals{};
    for (std::size_t i = 0; i <= branches; ++i) {
        std::copy(p.begin(), p.end(), targets.data() + i * vocab);
    }

    std::array<unsigned, vocab> observed{};
    std::array<unsigned, branches + 1> selected{};
    Philox proposer(701, stream), verifier(119, stream);
    Weights scratch{};
    Tree tree;
    for (unsigned trial = 0; trial < trials; ++trial) {
        Weights conditional = draft;
        for (std::size_t i = 0; i < branches; ++i) {
            const Token token = propose(conditional, proposer);
            nodes[i] = {prefix, token};
            std::copy(conditional.begin(), conditional.end(), proposals.data() + i * vocab);
            if (!replace) {
                conditional[token] = 0;
            }
        }
        CHECK(tree.assign(nodes) == Status::ok);
        Verification result;
        CHECK(verify_stochastic(tree, vocab, targets, proposals, scratch, verifier, result)
              == Status::ok);
        const auto index = result.length == 0 ? branches : result.accepted[0];
        ++selected[index];
        const auto first = result.length == 0 ? result.next_token : nodes[index].token;
        CHECK(first < vocab);
        ++observed[first];
    }
    double chi2 = 0;
    for (std::size_t i = 0; i < vocab; ++i) {
        const double expected = p[i] * trials;
        if (expected == 0) {
            CHECK(observed[i] == 0);
        } else {
            const double diff = observed[i] - expected;
            chi2 += diff * diff / expected;
        }
    }
    std::printf("%s n=%u chi2=%.4f accepted=[%u,%u,%u] fallback=%u\n",
                name, trials, chi2, selected[0], selected[1], selected[2], selected[3]);
    CHECK(chi2 < 16.27); // 3 degrees of freedom, upper 0.1% critical value.
    CHECK(selected[0] > 0 && selected[1] > 0 && selected[2] > 0 && selected[3] > 0);
}

} // namespace

void monte_carlo() {
    sample_case("biased iid", {70, 12, 8, 4, 6}, true, 0);
    sample_case("without replacement", {50, 1, 3, 40, 6}, false, 1);
    sample_case("sparse support", {0, 0, 1, 0, 9}, true, 2);
}

void conditional_sampling() {
    // Root proposals enumerate the two possible tokens, so one always wins.
    // Their child distributions differ and both have strongly biased drafts.
    constexpr unsigned trials = 100000;
    constexpr double p[]{6, 4,  2, 8,  7, 3,  1, 0,  1, 0,  1, 0,  1, 0};
    constexpr double q[]{1, 0,  0, 1, 19, 1,  1, 9, 19, 1,  1, 9};
    constexpr double joint[]{0.12, 0.48, 0.28, 0.12};
    Node nodes[]{{prefix, 0}, {prefix, 1}, {0, 0}, {1, 0}, {0, 0}, {1, 0}};
    Philox proposer(942), verifier(943);
    std::array<unsigned, 4> counts{};
    double scratch[2]{};
    Tree tree;
    for (unsigned i = 0; i < trials; ++i) {
        for (NodeId j = 2; j < std::size(nodes); ++j) {
            const double first = q[2 * j], second = q[2 * j + 1];
            nodes[j].token = proposer.uniform() < first / (first + second) ? 0 : 1;
        }
        CHECK(tree.assign(nodes) == Status::ok);
        Verification result;
        CHECK(verify_stochastic(tree, 2, p, q, scratch, verifier, result) == Status::ok);
        CHECK(result.length == 1 || result.length == 2);
        const auto root = result.accepted[0];
        CHECK(root < 2);
        if (result.length == 2) {
            CHECK(nodes[result.accepted[1]].parent == root && result.next_token == 0);
        }
        const Token second = result.length == 2 ? nodes[result.accepted[1]].token
                                                 : result.next_token;
        CHECK(second < 2);
        ++counts[2 * nodes[root].token + second];
    }
    double chi2 = 0;
    for (std::size_t i = 0; i < counts.size(); ++i) {
        const double expected = trials * joint[i];
        const double delta = counts[i] - expected;
        chi2 += delta * delta / expected;
    }
    std::printf("two-token joint n=%u chi2=%.4f\n", trials, chi2);
    CHECK(chi2 < 16.27);
}
