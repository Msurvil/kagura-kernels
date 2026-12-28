#include "spec_kv/spec_session.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace spec_kv;
using Tokens = std::vector<std::uint32_t>;
using Clock = std::chrono::steady_clock;

void require(bool ok) {
    if (!ok) {
        std::cerr << "Benchmark workload failed\n";
        std::exit(EXIT_FAILURE);
    }
}

template<class Operation, class Setup>
void measure(const std::string& name, std::size_t count, Operation operation, Setup after) {
    std::vector<double> samples(count);
    for (std::size_t i = 0; i < 100; ++i) {
        operation();
        after();
    }
    for (auto& sample : samples) {
        const auto start = Clock::now();
        operation();
        const auto stop = Clock::now();
        sample = std::chrono::duration<double, std::nano>(stop - start).count();
        after();
    }
    std::sort(samples.begin(), samples.end());
    const auto mean = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(count);
    const auto percentile = [&](std::size_t p) { return samples[(count * p + 99U) / 100U - 1U]; };
    std::cout << std::left << std::setw(20) << name << std::right << std::fixed
              << std::setprecision(1) << std::setw(12) << mean << std::setw(12) << percentile(50)
              << std::setw(12) << percentile(99) << std::setprecision(0) << std::setw(14) << 1e9 / mean
              << '\n';
}

void prefix_matches() {
    for (std::size_t depth = 1024; depth <= 32768; depth *= 2U) {
        PagePool pool(depth / 16U, 16);
        RadixTree tree(pool, depth + 1U);
        Tokens tokens(depth);
        std::iota(tokens.begin(), tokens.end(), 0U);
        require(tree.insert(tokens));
        measure("match " + std::to_string(depth), 2000, [&] {
            require(tree.match_prefix(tokens).matched_tokens == depth);
        }, [] {});
        require(tree.prefix_hit_tokens() == depth * 2100U && tree.verify_invariants());
    }
}

void speculative_batches() {
    constexpr std::size_t depth = 254;
    for (const auto count : {16U, 32U, 64U}) {
        PagePool pool(16U + 2U * count, 16);
        RadixTree tree(pool, depth + 1U);
        SpecSession parent(pool, tree, depth + 8U);
        require(parent.append_confirmed(Tokens(depth, 42)));
        std::vector<std::unique_ptr<SpecSession>> branches;
        std::vector<std::array<std::uint32_t, 8>> drafts(count);
        for (std::uint32_t i = 0U; i < count; ++i) {
            branches.push_back(std::make_unique<SpecSession>(pool, tree, depth + 8U));
            std::iota(drafts[i].begin(), drafts[i].end(), i);
        }
        // All drafts coexist, forcing a private copy of every partial tail.
        measure("batch " + std::to_string(count), 3000, [&] {
            for (std::size_t i = 0; i < count; ++i) {
                require(branches[i]->fork_from(parent) && branches[i]->begin_spec_step(drafts[i]));
            }
            for (auto& branch : branches) {
                require(branch->commit_spec_step(3) && branch->rollback_to(depth));
                branch->clear();
            }
        }, [] {});
        require(pool.free_pages() == 2U * count && tree.verify_invariants());
    }
}

void pressure_eviction() {
    constexpr std::size_t groups = 64, per_group = 4, size = 16;
    constexpr std::size_t pages = groups * (per_group + 1U);
    PagePool pool(pages, size);
    RadixTree tree(pool, pages * size + 1U);
    std::vector<Tokens> refill;
    for (std::uint32_t g = 0; g < groups; ++g) {
        for (std::uint32_t j = 0; j < per_group; ++j) {
            Tokens key(2U * size, g);
            key[size] = j;
            require(tree.insert(key));
            if (j == 0) {
                require(tree.pin_page(tree.page_for_prefix(key, 1)));
            } else {
                refill.push_back(key);
            }
        }
    }
    std::size_t cursor = 0;
    require(pool.free_pages() == 0 && tree.verify_invariants());
    measure("evict one", 20000, [&] {
        require(tree.evict_cold(1) == 1);
    }, [&] {
        // Refill between samples so each timed eviction starts from a full pool.
        require(tree.insert(refill[cursor]) && pool.free_pages() == 0);
        cursor = (cursor + 1U) % refill.size();
    });
    require(tree.stats().evictable_pages == refill.size() && tree.verify_invariants());
}

}  // namespace

int main() {
    std::cout << "Operation                  ns/op      p50 ns      p99 ns        ops/s\n";
    prefix_matches();
    speculative_batches();
    pressure_eviction();
}
