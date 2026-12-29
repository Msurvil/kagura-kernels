// SPDX-License-Identifier: MIT
#include <paged_kv/prefix_hash.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace paged_kv;
using Clock = std::chrono::steady_clock;
using Samples = std::array<double, 5>;

double elapsed_ns(Clock::time_point start) {
    return std::chrono::duration<double, std::nano>(Clock::now() - start).count();
}

double median(Samples samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void require(bool condition) {
    if (!condition) {
        std::fputs("benchmark validation failed\n", stderr);
        std::exit(EXIT_FAILURE);
    }
}

BlockHash128 bench_hash(std::size_t n, Backend backend) {
    constexpr std::size_t pages = 16384;
    constexpr int repeats = 32;
    std::mt19937_64 rng(643);
    std::vector<Token> data(n * pages);
    for (auto& token : data) token = static_cast<Token>(rng());
    BlockHasher hasher(backend);
    BlockHash128 parent{};
    Samples samples;
    for (auto& ns : samples) {
        const auto start = Clock::now();
        for (int pass = 0; pass < repeats; ++pass) {
            for (std::size_t i = 0; i < data.size(); i += n) {
                parent = hasher.hash(parent, {data.data() + i, n}, 42);
            }
        }
        ns = elapsed_ns(start) / (pages * repeats);
    }
    const auto ns = median(samples);
    std::printf("%-7s %6zu %12.2f %14.1f\n",
                hasher.backend() == Backend::Scalar ? "Scalar" : "AVX2",
                n, ns, 1000.0 * static_cast<double>(n) / ns);
    return parent;
}

struct Input {
    std::array<Token, 16> tokens;
    BlockHash128 hash;

    BlockKey key() const noexcept { return {hash, tokens}; }
};

void bench_index(std::uint32_t count, std::uint32_t load, const std::vector<Input>& data) {
    const auto capacity = (count * 100 + load - 1) / load;
    PrefixHashIndex index(capacity, 16);
    std::vector<std::uint32_t> order(count);
    std::iota(order.begin(), order.end(), 0U);
    std::mt19937_64 rng(6263);
    std::shuffle(order.begin(), order.end(), rng);
    for (std::uint32_t i = 0; i < count; ++i) {
        require(index.insert(data[i].key(), i).status == InsertStatus::Inserted);
    }

    Samples insert, hit, miss;
    for (std::size_t trial = 0; trial < insert.size(); ++trial) {
        const auto old_base = trial % 2 == 0 ? 0U : count;
        const auto new_base = count - old_base;

        // Alternate disjoint sets in batches. Only time fresh insertions.
        constexpr std::uint32_t batch = 256;
        double total = 0;
        for (std::uint32_t i = 0; i < count; i += batch) {
            for (auto j = i; j < i + batch; ++j) {
                require(index.release(data[old_base + j].key()));
            }
            const auto start = Clock::now();
            for (auto j = i; j < i + batch; ++j) {
                const auto id = new_base + j;
                require(index.insert(data[id].key(), id).status == InsertStatus::Inserted);
            }
            total += elapsed_ns(start);
        }
        require(index.size() == count);
        insert[trial] = total / count;

        auto start = Clock::now();
        for (const auto offset : order) {
            const auto id = new_base + offset;
            const auto result = index.lookup(data[id].key());
            require(result && result->page == id);
        }
        hit[trial] = elapsed_ns(start) / count;

        start = Clock::now();
        for (const auto offset : order) {
            require(!index.lookup(data[old_base + offset].key()));
        }
        miss[trial] = elapsed_ns(start) / count;
    }
    std::printf("%7u %5u%% %12.2f %12.2f %12.2f\n",
                count, load, median(hit), median(miss), median(insert));
}

} // namespace

int main() {
    std::puts("Hash    tokens      ns/page     M tokens/s");
    std::uint64_t checksum = 0;
    for (auto n : {16U, 32U, 64U}) {
        const auto scalar = bench_hash(n, Backend::Scalar);
        checksum ^= scalar.lo ^ scalar.hi;
        if (avx2_available()) require(bench_hash(n, Backend::AVX2) == scalar);
    }
    std::printf("Chain checksum %016llx\n", static_cast<unsigned long long>(checksum));

    constexpr std::uint32_t largest = 262144;
    std::vector<Input> data(2 * largest);
    std::mt19937_64 rng(29);
    BlockHasher hasher;
    for (auto& item : data) {
        for (auto& token : item.tokens) token = static_cast<Token>(rng());
        item.hash = hasher.hash({}, item.tokens);
    }
    std::puts("\nIndex (16 tokens, verified hits, precomputed hashes, median ns/op)");
    std::puts("  pages   load          hit         miss       insert");
    for (auto count : {65536U, 131072U, largest}) {
        for (auto load : {50U, 70U, 85U}) bench_index(count, load, data);
    }
}
