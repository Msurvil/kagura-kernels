// SPDX-License-Identifier: MIT
#include <spec_medusa_tree_builder/tree_builder.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

using namespace spec_medusa;
using Index = std::size_t;
using Clock = std::chrono::steady_clock;

constexpr Index depth = 16;
constexpr Index branching = 4;

struct Profile {
    std::string_view name;
    std::array<double, branching> first;
};

constexpr std::array profiles{
    Profile{"high", {0.80, 0.09, 0.04, 0.02}},
    Profile{"medium", {0.55, 0.18, 0.08, 0.04}},
    Profile{"low", {0.32, 0.15, 0.08, 0.05}},
};

volatile std::uint64_t observed;

template<class Operation>
double latency_us(Operation operation) {
    const auto batch = [&](Index iterations) {
        std::uint64_t checksum = 0;
        const auto start = Clock::now();
        for (Index i = 0; i < iterations; ++i) {
            checksum += operation();
        }
        const auto elapsed = Clock::now() - start;
        observed = checksum;
        return std::chrono::duration<double, std::micro>(elapsed).count();
    };

    // Warm up and choose a batch large enough to amortize clock overhead.
    Index iterations = 1;
    while (batch(iterations) < 1000.0) {
        iterations *= 2;
    }
    std::array<double, 7> samples{};
    for (auto& sample : samples) {
        sample = batch(iterations) / static_cast<double>(iterations);
    }
    std::ranges::sort(samples);
    return samples[samples.size() / 2];
}

void benchmark(const Profile& profile, Index n) {
    Probabilities probs(depth, std::vector<double>(profile.first.begin(), profile.first.end()));
    for (Index d = 1; d < depth; ++d) {
        for (Index r = 0; r < branching; ++r) {
            probs[d][r] = 0.97 * probs[d - 1][r];
        }
    }
    const std::vector<Index> caps(depth, 12);
    const auto greedy = build_optimal_draft_tree(probs, n, depth, branching);
    const auto capped = build_optimal_draft_tree(probs, n, depth, branching, caps);
    if (greedy.size() != n || capped.size() != n) {
        throw std::runtime_error("unexpected tree size");
    }
    const double greedy_us = latency_us([&] {
        const auto tree = build_optimal_draft_tree(probs, n, depth, branching);
        return tree.size() + tree.back().rank_choice;
    });
    const double dp_us = latency_us([&] {
        const auto tree = build_optimal_draft_tree(probs, n, depth, branching, caps);
        return tree.size() + tree.back().rank_choice;
    });

    std::vector<Index> parents(n), depths(n), ranks(n), widths(depth);
    std::vector<std::uint64_t> mask(n * mask_words_per_row(n));
    const FlatTreeBuffers out{parents, depths, ranks, mask, widths};
    const double flat_us = latency_us([&] {
        if (!flatten_draft_tree(greedy, out)) {
            throw std::runtime_error("flattening failed");
        }
        return mask.back() + widths.front();
    });
    const double mask_us = latency_us([&] {
        if (!build_causal_mask(parents, mask)) {
            throw std::runtime_error("mask generation failed");
        }
        return mask.back();
    });

    std::cout << std::setw(8) << profile.name << std::setw(5) << n
              << std::setw(10) << expected_accepted_tokens(greedy, probs)
              << std::setw(12) << expected_accepted_tokens(capped, probs)
              << std::setw(12) << greedy_us << std::setw(12) << dp_us
              << std::setw(12) << flat_us << std::setw(12) << mask_us << '\n';
}

} // namespace

int main() {
    std::cout << "D=16 K=4 cap=12 per depth, median of 7 batches\n"
              << " profile    N    tokens   dp_tokens   greedy_us       dp_us     flat_us     mask_us\n"
              << std::fixed << std::setprecision(4);
    for (const auto& profile : profiles) {
        for (const Index n : {16U, 32U, 64U, 128U}) {
            benchmark(profile, n);
        }
    }
}
