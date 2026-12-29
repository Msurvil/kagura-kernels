// SPDX-License-Identifier: MIT
#include "numa_work_steal_pool/work_steal_pool.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using Index = std::size_t;
using Clock = std::chrono::steady_clock;
constexpr Index tiles = 256;
constexpr Index spin = 1024;

struct Timing {
    double median;
    double p95;
};

template<class Fn>
Timing measure(Index warmups, Index trials, Fn&& fn) {
    std::vector<double> times(trials);
    for (Index i = 0; i < warmups; ++i) {
        fn();
    }
    for (auto& sample : times) {
        const auto start = Clock::now();
        fn();
        sample = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    return {times[trials / 2], times[(95 * trials - 1) / 100]};
}

struct alignas(64) Cell {
    float value = 0;
};
using Output = std::array<Cell, tiles>;

void fan_out(numa::WorkStealPool& pool, Index threads) {
    for (auto count : {16u, 32u, 64u, 128u, 256u}) {
        Output counters{};
        const Timing time = measure(100, 2000, [&] {
            pool.parallel_for(0, count, 1, [&](Index i) { counters[i].value += 1; });
        });
        for (Index i = 0; i < count; ++i) {
            if (counters[i].value != 2100) {
                throw std::runtime_error("incorrect fan-out count");
            }
        }
        std::printf("%7zu %7u %10.3f %10.3f\n", threads, count, time.median, time.p95);
    }
}

// A recurrent multiply-add with 64x more work in the first eighth of the tiles.
void kernel(Output& output, Index i) {
    float value = output[i].value + static_cast<float>(i + 1);
    const Index steps = i < tiles / 8 ? 8192 : 128;
    for (Index j = 0; j < steps; ++j) {
        value = value * 0.9999f + 0.03125f;
    }
    output[i].value = value;
}

// Same caller participation and thread count as the pool. Each thread keeps
// one contiguous partition for the whole run, with no redistribution.
Timing static_split(Index threads, Output& output) {
    std::barrier gate(static_cast<std::ptrdiff_t>(threads));
    bool stop = false;
    auto partition = [&](Index rank) {
        const Index last = tiles * (rank + 1) / threads;
        for (Index i = tiles * rank / threads; i < last; ++i) {
            kernel(output, i);
        }
    };
    std::vector<std::jthread> workers;
    workers.reserve(threads - 1);
    auto finish = [&] {
        stop = true;
        for (Index missing = workers.size() + 1; missing < threads; ++missing) {
            gate.arrive_and_drop();
        }
        gate.arrive_and_wait();
    };
    try {
        for (Index rank = 1; rank < threads; ++rank) {
            workers.emplace_back([&, rank] {
                for (;;) {
                    gate.arrive_and_wait();
                    if (stop) {
                        return;
                    }
                    partition(rank);
                    gate.arrive_and_wait();
                }
            });
        }
        const Timing timings = measure(5, 51, [&] {
            gate.arrive_and_wait();
            partition(0);
            gate.arrive_and_wait();
        });
        finish();
        return timings;
    } catch (...) {
        finish();
        throw;
    }
}
} // namespace

int main() {
    std::puts("Tiny parallel_for including join (us), spin = 1024");
    std::puts("threads   tasks     median        p95");
    for (Index threads = 2; threads <= 4; ++threads) {
        numa::WorkStealPool pool(threads - 1, spin);
        fan_out(pool, threads);
    }
    std::puts("\nImbalanced workload (median us)");
    std::puts("threads      static    stealing    speedup");
    for (Index threads = 2; threads <= 4; ++threads) {
        Output baseline{}, dynamic{};
        const auto fixed = static_split(threads, baseline);
        numa::WorkStealPool pool(threads - 1, spin);
        const auto stolen = measure(5, 51, [&] {
            pool.parallel_for(0, tiles, 1, [&](Index i) { kernel(dynamic, i); });
        });
        for (Index i = 0; i < tiles; ++i) {
            if (std::abs(baseline[i].value - dynamic[i].value) > 0.001f) {
                throw std::runtime_error("static and dynamic results differ");
            }
        }
        std::printf("%7zu %11.3f %11.3f %9.2fx\n",
                    threads, fixed.median, stolen.median, fixed.median / stolen.median);
    }
}
