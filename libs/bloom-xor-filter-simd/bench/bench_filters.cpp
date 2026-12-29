// SPDX-License-Identifier: MIT
#include "bloom_xor_filter_simd.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <numeric>

namespace {

using Key = std::uint64_t;
using Clock = std::chrono::steady_clock;
using Bloom = bxf::BlockedBloomFilter;
constexpr std::size_t query_count = 1'000'000;
volatile std::size_t observed_hits = 0;

template<bool Dependent, class Filter>
double measure(const Filter& filter, std::span<const Key> queries) {
    std::array<double, 7> samples{};
    // Discard a warmup pass. Keep construction and probe generation out of timing.
    for (std::size_t pass = 0; pass <= samples.size(); ++pass) {
        std::size_t hits = 0;
        bool previous = false;
        const auto start = Clock::now();
        std::atomic_signal_fence(std::memory_order_seq_cst);
        for (auto key : queries) {
            if constexpr (Dependent) {
                // Feed the last result into this lookup without changing the high bit.
                key ^= static_cast<Key>(previous);
            }
            previous = filter.contains(key);
            hits += previous;
        }
        std::atomic_signal_fence(std::memory_order_seq_cst);
        const auto stop = Clock::now();
        observed_hits = hits;
        if (pass != 0) {
            const std::chrono::duration<double, std::nano> elapsed = stop - start;
            samples[pass - 1] = elapsed.count() / static_cast<double>(queries.size());
        }
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template<class Filter>
void report(const char* name, const Filter& filter, std::size_t count, std::span<const Key> queries) {
    const auto serial = measure<true>(filter, queries);
    const auto batch = measure<false>(filter, queries);
    const auto bits = 8.0 * static_cast<double>(filter.payload_bytes()) / static_cast<double>(count);
    std::printf("%9zu  %-14s %10.4f  %13.2f  %12.2f  %12.2f\n",
                count, name, bits, serial, batch, 1000.0 / batch);
}

void bloom_report(const char* name, Bloom::Backend backend,
                  std::span<const Key> keys, std::span<const Key> queries) {
    Bloom bloom(keys.size(), backend);
    for (auto key : keys) {
        bloom.insert(key);
    }
    report(name, bloom, keys.size(), queries);
}

} // namespace

int main() {
    std::vector<Key> queries(query_count);
    for (std::size_t i = 0; i < queries.size(); ++i) {
        // The high bit separates absent queries from the inserted range.
        queries[i] = (i * 0xd1342543de82ef95ULL) | (Key{1} << 63);
    }
    std::puts("Median of 7 passes, 1M absent queries per pass");
    std::puts("     keys  filter           bits/key    serial ns/q    batch ns/q   M queries/s");
    for (const std::size_t count : {100'000U, 1'000'000U}) {
        std::vector<Key> keys(count);
        std::iota(keys.begin(), keys.end(), Key{0});
        bloom_report("Bloom scalar", Bloom::Backend::Scalar, keys, queries);
        if (Bloom::avx2_available()) {
            bloom_report("Bloom AVX2", Bloom::Backend::AVX2, keys, queries);
        }
        report("XorFilter8", bxf::XorFilter8(keys), count, queries);
        report("XorFilter16", bxf::XorFilter16(keys), count, queries);
    }
}
