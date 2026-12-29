// SPDX-License-Identifier: MIT
#include <mpmc/bounded_queue.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <latch>
#include <thread>
#include <vector>

namespace {

using clock_type = std::chrono::steady_clock;
using nanoseconds = std::chrono::duration<double, std::nano>;
using queue_type = mpmc::bounded_queue<std::uint64_t>;
constexpr std::size_t transfers = 8'000'000;
constexpr std::size_t capacity = 4096;

struct worker_result {
    clock_type::time_point finish;
    clock_type::duration elapsed;
    std::uint64_t sum;
};

struct sample {
    double mops;
    double wall_ns;
    double worker_ns;
};

template<std::size_t Width, bool Producer>
worker_result work(queue_type& queue, std::size_t id, std::size_t quota,
                   std::latch& ready, std::latch& go) {
    std::array<std::uint64_t, Width> items{};
    if constexpr (Producer) items.fill(id + 1);
    std::uint64_t sum = 0;
    ready.count_down();
    go.wait();
    const auto start = clock_type::now();
    while (quota != 0) {
        std::size_t done;
        if constexpr (Producer) {
            if constexpr (Width == 1) done = queue.try_push(items[0]);
            else done = queue.try_push_batch(items.data(), (std::min)(Width, quota));
        } else {
            if constexpr (Width == 1) done = queue.try_pop(items[0]);
            else done = queue.try_pop_batch(items.data(), (std::min)(Width, quota));
            for (std::size_t i = 0; i < done; ++i) sum += items[i];
        }
        quota -= done;
        if (!done) std::this_thread::yield();
    }
    const auto finish = clock_type::now();
    return {finish, finish - start, sum};
}

template<std::size_t Width>
sample measure(std::size_t pairs) {
    queue_type queue(capacity);
    std::latch ready(static_cast<std::ptrdiff_t>(2 * pairs)), go(1);
    std::vector<worker_result> results(2 * pairs);
    std::vector<std::thread> threads;
    const auto quota = transfers / pairs;
    for (std::size_t i = 0; i < pairs; ++i) {
        threads.emplace_back([&, i] {
            results[2 * i] = work<Width, true>(queue, i, quota, ready, go);
        });
        threads.emplace_back([&, i] {
            results[2 * i + 1] = work<Width, false>(queue, i, quota, ready, go);
        });
    }
    ready.wait();
    const auto start = clock_type::now();
    go.count_down();
    for (auto& thread : threads) thread.join();

    std::uint64_t sum = 0;
    auto last = start;
    clock_type::duration elapsed{};
    for (const auto& result : results) {
        sum += result.sum;
        last = (std::max)(last, result.finish);
        elapsed += result.elapsed;
    }
    if (!queue.empty() || sum != transfers * (pairs + 1) / 2) {
        std::cerr << "transfer count or checksum mismatch\n";
        std::exit(EXIT_FAILURE);
    }
    constexpr double operations = 2.0 * transfers;
    const auto wall_ns = nanoseconds(last - start).count() / operations;
    return {1000.0 / wall_ns, wall_ns, nanoseconds(elapsed).count() / operations};
}

template<std::size_t Width>
void report(std::size_t pairs) {
    std::array<sample, 3> runs;
    for (auto& run : runs) run = measure<Width>(pairs);
    std::sort(runs.begin(), runs.end(), [](sample a, sample b) { return a.mops < b.mops; });
    const auto& median = runs[1];
    std::cout << pairs << 'P' << pairs << "C    " << (Width == 1 ? "single " : "batch-8")
              << std::fixed << std::setprecision(2) << std::setw(11) << median.mops
              << std::setw(15) << median.wall_ns << std::setw(16) << median.worker_ns << '\n';
}

} // namespace

int main() {
    std::cout << "Median of 3 runs, " << transfers << " transfers/run, capacity " << capacity
              << "\nOne op = one item pushed or popped. Retries included.\n"
              << "threads mode       M ops/s     wall ns/op    worker ns/op\n";
    for (std::size_t pairs : {1u, 2u, 4u}) {
        report<1>(pairs);
        report<8>(pairs);
    }
}
