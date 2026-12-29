// SPDX-License-Identifier: MIT
#include "engram/engram.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

namespace {
using namespace engram;
using Clock = std::chrono::steady_clock;
using Row = std::uint64_t;
constexpr std::size_t width = 128;

double elapsed_ns(Clock::time_point start) {
    return std::chrono::duration<double, std::nano>(Clock::now() - start).count();
}

void hash_bench(std::size_t heads, HashBackend backend) {
    RollingHasher hasher(10000019, heads, backend);
    std::array<std::int32_t, 4096> tokens{};
    std::mt19937 rng(12);
    for (auto& token : tokens) {
        token = static_cast<std::int32_t>(rng() % 65536);
    }
    (void)hasher.hash_window(tokens);
    std::uint64_t sum = 0;
    constexpr unsigned repeats = 512;
    const auto start = Clock::now();
    for (unsigned i = 0; i < repeats; ++i) {
        for (auto token : tokens) {
            const auto& frame = hasher.push(token);
            sum += frame.order(4).rows[heads - 1];
        }
    }
    const double ns = elapsed_ns(start) / (repeats * tokens.size());
    std::cout << (backend == HashBackend::scalar ? "Scalar" : "AVX2") << ", " << heads
              << " heads, orders 2-4   " << 1000 / ns << " M tokens/s   " << ns
              << " ns/token   checksum " << sum << '\n';
}

void cache_bench() {
    constexpr std::size_t capacity = 8192;
    HotRowCache cache(capacity, width);
    std::array<std::byte, width> data{};
    for (Row i = 0; i < capacity; ++i) {
        data[0] = static_cast<std::byte>(i & 255);
        if (!cache.put(i, data)) {
            std::abort();
        }
    }
    std::mt19937 rng(17);
    std::array<Row, 16384> lookups{};
    for (auto& row : lookups) {
        row = rng() % capacity;
    }
    constexpr unsigned repeats = 128;
    std::uint64_t sum = 0;
    const auto start = Clock::now();
    for (unsigned i = 0; i < repeats; ++i) {
        for (auto row : lookups) {
            sum += std::to_integer<unsigned>(cache.get(row).front());
        }
    }
    const double ns = elapsed_ns(start) / (repeats * lookups.size());
    std::cout << "Cache, 8192 resident rows   " << ns << " ns/lookup   checksum " << sum << '\n';
}

void planner_bench() {
    constexpr std::size_t count = 512;
    constexpr std::size_t batches = 10000;
    std::vector<std::array<Row, count>> inputs(64);
    std::mt19937 rng(87);
    for (auto& batch : inputs) {
        for (auto& row : batch) {
            row = rng() % 16384;
        }
    }
    ReadPlanner planner(count, width, 1024, 65536);
    std::size_t sum = 0;
    const auto start = Clock::now();
    for (std::size_t i = 0; i < batches; ++i) {
        if (planner.plan(inputs[i % inputs.size()]) != PlanStatus::ok) {
            std::abort();
        }
        sum += planner.segments().size();
    }
    const double us = elapsed_ns(start) / (batches * 1000);
    std::cout << "Planner, 512 requests   " << us << " us/batch   total segments " << sum << '\n';
}

// Each draw selects a four-token phrase. Rolling windows also span phrase boundaries.
std::vector<std::int32_t> zipf_trace(std::size_t count) {
    std::array<double, 8192> cdf{};
    double total = 0;
    for (std::size_t i = 0; i < cdf.size(); ++i) {
        total += std::pow(static_cast<double>(i + 1), -1.18);
        cdf[i] = total;
    }
    std::mt19937_64 rng(98927);
    std::vector<std::int32_t> tokens(count);
    std::int32_t phrase = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (i % 4 == 0) {
            const auto draw = std::generate_canonical<double, 53>(rng) * total;
            phrase = static_cast<std::int32_t>(std::lower_bound(cdf.begin(), cdf.end(), draw) - cdf.begin());
        }
        tokens[i] = 4 * phrase + static_cast<std::int32_t>(i % 4);
    }
    return tokens;
}

constexpr std::size_t tokens_per_step = 32;
constexpr std::size_t heads = 4;
constexpr std::size_t requests = tokens_per_step * heads * 3;
constexpr std::size_t table_rows = 65536;
constexpr std::size_t steps = 2048;

class Worker {
    RollingHasher hasher_{table_rows, heads};
    HotRowCache cache_{4096, width};
    ReadPlanner planner_{requests, width, 1024, 65536};
    std::vector<std::byte> table_;
    std::vector<std::byte> reads_;
    std::array<Row, requests> missed_{};
    std::array<std::size_t, requests> destinations_{};
    std::array<std::size_t, requests> starts_{};
    std::uint64_t bytes_read_{}, unique_bytes_{};

public:
    std::uint64_t expected{};

    explicit Worker(std::span<const std::int32_t> prefix)
        : table_(table_rows * width), reads_(requests * ReadPlanner::sector_bytes) {
        (void)hasher_.hash_window(prefix);
        for (Row row = 0; row < table_rows; ++row) {
            for (std::size_t pos = 0; pos < width; pos += sizeof(Row)) {
                std::memcpy(table_.data() + row * width + pos, &row, sizeof(row));
            }
        }
    }

    bool fill(std::span<const std::int32_t> tokens, std::span<std::byte> output) {
        std::size_t misses = 0, dest = 0;
        for (auto token : tokens) {
            const auto& frame = hasher_.push(token);
            for (const auto& order : frame.orders) {
                for (std::size_t h = 0; h < heads; ++h) {
                    const auto row = order.rows[h];
                    expected += (dest + 1) * row;
                    const auto hit = cache_.get(row);
                    if (hit.empty()) {
                        missed_[misses] = row;
                        destinations_[misses++] = dest;
                    } else {
                        std::memcpy(output.data() + dest * width, hit.data(), width);
                    }
                    ++dest;
                }
            }
        }
        if (planner_.plan(std::span{missed_}.first(misses)) != PlanStatus::ok) {
            return false;
        }

        // Simulate one external read per segment into a packed scratch buffer.
        std::size_t used = 0, index = 0;
        for (const auto [offset, bytes] : planner_.segments()) {
            if (used + bytes > reads_.size() || offset + bytes > table_.size()) {
                return false;
            }
            starts_[index++] = used;
            std::memcpy(reads_.data() + used, table_.data() + offset, bytes);
            used += bytes;
        }
        bytes_read_ += used;
        unique_bytes_ += planner_.unique_indices().size() * width;
        for (std::size_t i = 0; i < misses; ++i) {
            const auto [segment, pos, bytes] = planner_.scatter()[i];
            std::memcpy(output.data() + destinations_[i] * width,
                        reads_.data() + starts_[segment] + pos, bytes);
        }
        for (auto i : planner_.unique_indices()) {
            if (!cache_.put(missed_[i], output.subspan(destinations_[i] * width, width))) {
                return false;
            }
        }
        return true;
    }

    void report(double ns) const {
        const auto stats = cache_.stats();
        const double hits = static_cast<double>(stats.hits);
        std::cout << "Zipf(1.18), memory-backed, two threads   "
                  << hits * 100 / (hits + static_cast<double>(stats.misses)) << "% hits   "
                  << static_cast<double>(bytes_read_) / static_cast<double>(unique_bytes_)
                  << "x read amplification   " << ns / (steps * 1000) << " us/step   checksum "
                  << expected << '\n';
    }
};

void pipeline_bench() {
    const auto trace = zipf_trace(steps * tokens_per_step + 3);
    Worker worker(std::span{trace}.first(3));
    PrefetchRing ring(requests * width);
    std::uint64_t actual = 0;
    const auto start = Clock::now();
    std::thread io([&] {
        for (std::size_t step = 0; step < steps;) {
            const auto result = ring.try_prefetch(step, [&](auto bytes) {
                const auto tokens = std::span{trace}.subspan(3 + step * tokens_per_step, tokens_per_step);
                return worker.fill(tokens, bytes);
            });
            if (result == PrefetchResult::published) {
                ++step;
            } else if (result == PrefetchResult::busy) {
                std::this_thread::yield();
            } else {
                std::abort();
            }
        }
    });
    for (std::size_t step = 0; step < steps; ++step) {
        while (!ring.try_consume(step, [&](auto bytes) {
            for (std::size_t i = 0; i < requests; ++i) {
                Row row;
                std::memcpy(&row, bytes.data() + i * width, sizeof(row));
                actual += (i + 1) * row;
            }
        })) {
            std::this_thread::yield();
        }
    }
    io.join();
    const auto ns = elapsed_ns(start);
    if (actual != worker.expected) {
        std::abort();
    }
    worker.report(ns);
}
} // namespace

int main() {
    std::cout << std::fixed << std::setprecision(2);
    for (auto count : {4U, 8U}) {
        hash_bench(count, HashBackend::scalar);
        if (avx2_available()) {
            hash_bench(count, HashBackend::avx2);
        }
    }
    cache_bench();
    planner_bench();
    pipeline_bench();
}
