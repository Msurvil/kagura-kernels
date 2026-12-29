// SPDX-License-Identifier: MIT
#include <spec_draft_verify_tree/spec_draft_verify_tree.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

using namespace spec_verify;
constexpr std::size_t vocab = 32768;

void require(bool condition) {
    if (!condition) {
        std::cerr << "Unexpected benchmark result\n";
        std::exit(EXIT_FAILURE);
    }
}

template<class Work>
double microseconds(Work work) {
    // Warm up and adapt the batch size to give the clock enough resolution.
    const auto batch = [&](std::size_t rounds) {
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < rounds; ++i) {
            work();
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        return std::chrono::duration<double, std::micro>(elapsed).count();
    };
    std::size_t rounds = 1;
    while (batch(rounds) < 10000) {
        rounds *= 2;
    }
    std::array<double, 7> samples{};
    for (auto& value : samples) {
        value = batch(rounds) / static_cast<double>(rounds);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void measure(std::size_t k, bool branching) {
    const auto n = k + 1;
    std::vector<NodeId> parents(n, no_node), workspace(n * DraftTree::storage_per_node);
    std::vector<TokenId> tokens(n, -1);
    std::vector<float> logits(n * vocab);
    std::vector<double> p(n * vocab), q(n * vocab), scratch(vocab);
    for (std::size_t i = 1; i < n; ++i) {
        // Binary case starts with one proposal, then forks at each level.
        parents[i] = static_cast<NodeId>(branching ? i / 2 : i - 1);
        tokens[i] = static_cast<TokenId>(i);
        q[i * vocab + i] = 1;
    }
    // Prefer the last child, forcing rejection of the first at every fork.
    // Leaves predict token 0. All distributions use dense row storage.
    std::size_t accepted = 0;
    std::size_t end = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto first = branching && i != 0 ? 2 * i : i + 1;
        const auto last = branching ? std::min(2 * i + 1, k) : first;
        const auto choice = first <= k ? last : 0;
        p[i * vocab + choice] = 1;
        logits[i * vocab + choice] = 1;
        if (i == end && choice != 0) {
            ++accepted;
            end = choice;
        }
    }

    DraftTree tree;
    require(tree.build(parents, tokens, workspace) == Status::ok);
    std::vector<std::uint64_t> mask(n * tree.words_per_row());
    std::vector<NodeId> nodes(k);
    std::vector<TokenId> emitted(n);
    const Path out{nodes, emitted};
    Philox rng(17);
    const auto check = [&](Result result) {
        require(result.status == Status::ok && result.accepted == accepted &&
                result.bonus == 0 && emitted[accepted - 1] == static_cast<TokenId>(end));
    };

    const auto mask_us = microseconds([&] {
        require(tree.build_mask(mask) == Status::ok);
        require((mask[end * tree.words_per_row()] & 1U) != 0);
    });
    const auto greedy_us = microseconds([&] { check(verify_greedy(tree, vocab, logits, out)); });
    const auto stochastic_us = microseconds([&] {
        check(verify_stochastic(tree, vocab, p, q, rng, scratch, out));
    });
    std::cout << (branching ? "binary" : "chain ") << std::setw(5) << k
              << std::setw(9) << accepted << std::setw(12) << mask_us
              << std::setw(14) << greedy_us << std::setw(16) << stochastic_us << '\n';
}

}  // namespace

int main() {
    std::cout << "vocab = " << vocab << ", median us/round\n"
              << "shape     K accepted        mask        greedy      stochastic\n"
              << std::fixed << std::setprecision(3);
    for (const bool branching : {false, true}) {
        for (const std::size_t k : {4U, 8U, 16U, 64U}) {
            measure(k, branching);
        }
    }
}
