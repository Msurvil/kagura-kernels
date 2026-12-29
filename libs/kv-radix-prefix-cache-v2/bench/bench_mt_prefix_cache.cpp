// SPDX-License-Identifier: MIT
#include "kv_radix/prefix_cache.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

namespace {
using namespace kv_radix;
using Clock = std::chrono::steady_clock;
constexpr std::size_t tenants = 64;
constexpr std::size_t operations = 400'000;
constexpr std::array<Token, 8> hot{0, 1, 2, 3, 4, 5, 6, 7};

struct Result {
    double ns;
    std::size_t hits;
};

Result run(std::size_t threads, bool mixed) {
    Config config{4 * tenants, 4, 32};
    for (TenantId i = 0; i < tenants; ++i) config.tenants.emplace(i, TenantPolicy{2, 4});
    PrefixCache cache(config, [](Release) {});
    for (TenantId i = 0; i < tenants; ++i) {
        const std::array<PageId, 2> ids{i * 4, i * 4 + 1};
        if (cache.insert({i, 0}, hot, ids, {{}, 64}) != InsertResult::inserted) std::abort();
        for (Token k : {1u, 2u}) {
            const std::array<Token, 4> cold{k, 0, 0, 0};
            const std::array<PageId, 1> id{i * 4 + k + 1};
            if (cache.insert({i, 0}, cold, id) != InsertResult::inserted) std::abort();
        }
    }
    std::vector<std::size_t> hits(threads);
    std::vector<std::thread> workers;
    Clock::time_point begin, end;
    auto participants = static_cast<std::ptrdiff_t>(threads);
    std::barrier start(participants, [&]() noexcept { begin = Clock::now(); });
    std::barrier finish(participants, [&]() noexcept { end = Clock::now(); });
    for (std::size_t w = 0; w < threads; ++w) {
        workers.emplace_back([&, w] {
            std::mt19937 rng(static_cast<unsigned>(w + 1));
            std::size_t full_hits = 0;
            start.arrive_and_wait();
            for (std::size_t i = 0; i < operations / threads; ++i) {
                const NamespaceId ns{rng() % tenants, 0};
                if (mixed && (i + w) % 10 == 0) {
                    const auto serial = i * threads + w;
                    const std::array<Token, 4> key{static_cast<Token>(serial + 3), 0, 0, 0};
                    const std::array<PageId, 1> id{serial + 4 * tenants};
                    if (cache.insert(ns, key, id) != InsertResult::inserted) std::abort();
                } else {
                    auto lease = cache.lookup(ns, hot);
                    full_hits += lease.matched_tokens() == hot.size();
                }
            }
            finish.arrive_and_wait();
            hits[w] = full_hits;
        });
    }
    for (auto& worker : workers) worker.join();
    if (!cache.verify_invariants()) std::abort();
    std::size_t total_hits = 0;
    for (auto count : hits) total_hits += count;
    return {std::chrono::duration<double, std::nano>(end - begin).count() / operations, total_hits};
}
} // namespace

int main() {
    std::cout << tenants << " tenants, " << operations << " ops/trial, median of 5 trials\n"
              << "workload  threads    M ops/s      ns/op     full hits\n";
    for (bool mixed : {false, true}) {
        for (std::size_t threads : {1u, 2u, 4u}) {
            std::array<Result, 5> trials{};
            for (auto& result : trials) result = run(threads, mixed);
            std::ranges::sort(trials, {}, &Result::ns);
            auto result = trials[trials.size() / 2];
            const auto lookups = mixed ? operations * 9 / 10 : operations;
            std::cout << (mixed ? "90/10 " : "lookup") << std::setw(10) << threads
                      << std::fixed << std::setprecision(3) << std::setw(11) << 1000 / result.ns
                      << std::setprecision(1) << std::setw(11) << result.ns
                      << std::setw(10) << result.hits << '/' << lookups << std::endl;
        }
    }
}
