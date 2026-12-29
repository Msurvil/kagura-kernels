// SPDX-License-Identifier: MIT
#include "consistent_hash_ring.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <string_view>
#include <vector>

namespace {
using namespace consistent_hash;
using Clock = std::chrono::steady_clock;
using Keys = std::span<const std::uint64_t>;
constexpr int trials = 7;
using Timings = std::array<double, trials>;

double median(Timings samples) {
    std::sort(samples.begin(), samples.end());
    return samples[trials / 2];
}

template<class Router>
std::uint64_t lookup_batch(const Router& router, Keys keys) {
    std::uint64_t sum = 0;
    for (const auto key : keys) {
        sum += router.route(key).value();
    }
    return sum;
}

template<class Router, class Nodes>
void measure(std::string_view name, const Nodes& nodes, Keys keys) {
    const Router router(nodes);
    auto checksum = lookup_batch(router, keys); // warm up
    Timings lookups{};
    for (auto& time : lookups) {
        const auto start = Clock::now();
        checksum += lookup_batch(router, keys);
        const auto end = Clock::now();
        time = std::chrono::duration<double, std::nano>(end - start).count() /
               static_cast<double>(keys.size());
    }

    Timings rebuilds{};
    for (auto& time : rebuilds) {
        const auto start = Clock::now();
        const Router rebuilt(nodes);
        const auto end = Clock::now();
        time = std::chrono::duration<double, std::milli>(end - start).count();
        checksum += rebuilt.route(keys.front()).value();
    }

    const auto ns = median(lookups);
    std::cout << std::left << std::setw(20) << name << std::right << std::setw(6) << nodes.size()
              << std::fixed << std::setprecision(2) << std::setw(13) << ns
              << std::setw(14) << 1000.0 / ns << std::setprecision(3) << std::setw(14)
              << median(rebuilds) << std::setw(14) << checksum << '\n';
}

} // namespace

int main() {
    std::vector<std::uint64_t> keys(1'000'000);
    std::mt19937_64 random(2026);
    std::generate(keys.begin(), keys.end(), [&] { return random(); });
    std::cout << "Median of " << trials << " trials, " << keys.size()
              << " prehashed keys per trial\n"
              << "Router               Nodes     ns/route    M routes/s    rebuild ms"
                 "      checksum\n";
    for (const auto count : {8U, 32U, 128U}) {
        std::vector<NodeId> ids(count);
        std::iota(ids.begin(), ids.end(), NodeId{0});
        std::vector<Node> nodes;
        for (const auto id : ids) {
            nodes.push_back({id});
        }
        measure<ConsistentHashRing>("ConsistentHashRing", nodes, keys);
        measure<MaglevRouter>("MaglevRouter", ids, keys);
    }
}
