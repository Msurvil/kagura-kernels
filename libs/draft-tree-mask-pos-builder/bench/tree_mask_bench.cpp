#include <draft_tree/tree.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
using namespace draft_tree;

constexpr std::size_t iterations = 100'000;
constexpr std::size_t rounds = 9;

template<class Operation>
double median_ns(Operation run, std::uint64_t& checksum) {
    using Clock = std::chrono::steady_clock;
    std::array<double, rounds> times{};
    for (std::size_t i = 0; i < iterations / 10; ++i) {
        checksum += run(i);
    }
    for (auto& time : times) {
        std::uint64_t sum = 0;
        const auto start = Clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            sum += run(i);
        }
        const auto elapsed = Clock::now() - start;
        checksum += sum;
        time = std::chrono::duration<double, std::nano>(elapsed).count() / iterations;
    }
    std::sort(times.begin(), times.end());
    return times[rounds / 2];
}

void benchmark(std::size_t n, std::uint64_t& checksum) {
    // A breadth-first binary tree. Cycle the verified path over all leaves.
    std::array<Parent, max_nodes> parents{};
    std::array<Token, max_nodes> tokens{};
    std::array<std::array<Token, max_nodes>, max_nodes> predictions{};
    parents[0] = -1;
    for (std::size_t i = 1; i < n; ++i) {
        parents[i] = static_cast<Parent>((i - 1) / 2);
        tokens[i] = static_cast<Token>(100 + i);
    }
    const auto leaf_count = n - n / 2;
    for (std::size_t k = 0; k < leaf_count; ++k) {
        auto node = n / 2 + k;
        predictions[k][node] = static_cast<Token>(200 + k);
        while (node > 0) {
            const auto p = static_cast<std::size_t>(parents[node]);
            predictions[k][p] = tokens[node];
            node = p;
        }
    }

    Tree tree;
    const auto build = [&](std::size_t i) {
        if (tree.build(std::span{parents}.first(n), std::span{tokens}.first(n),
                       static_cast<Position>(i)) != Error::none) {
            std::abort();
        }
        return tree.causal_mask().back() ^ static_cast<std::uint64_t>(tree.position_ids().back());
    };
    const auto extract = [&](std::size_t i) {
        const auto path = tree.extract_accepted_path(std::span{predictions[i % leaf_count]}.first(n));
        if (path.error != Error::none || path.count == 0) {
            std::abort();
        }
        return static_cast<std::uint64_t>(path.bonus_token) + path.kv_gather_indices[path.count - 1];
    };
    const auto build_ns = median_ns(build, checksum);
    const auto extract_ns = median_ns(extract, checksum);
    const auto both_ns = median_ns([&](std::size_t i) {
        const auto row = build(i);
        return row + extract(i);
    }, checksum);
    std::printf("%3zu %12.2f %12.2f %12.2f %12.2f\n",
                n, build_ns, extract_ns, both_ns, 1000.0 / both_ns);
}

} // namespace

int main() {
    std::uint64_t checksum = 0;
    std::printf("Median ns/tree over %zu rounds of %zu iterations\n", rounds, iterations);
    std::puts("  N        build      extract     combined     Mtrees/s");
    constexpr std::array<std::size_t, 4> sizes{5, 16, 32, 64};
    for (const auto n : sizes) {
        benchmark(n, checksum);
    }
    std::printf("checksum %llu\n", static_cast<unsigned long long>(checksum));
}
