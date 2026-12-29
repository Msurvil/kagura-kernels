#include "llc_scratch/pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <thread>

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t trials = 7;
constexpr std::size_t workers = 8;
constexpr int updates = 500000;
constexpr std::size_t batch = 256;
constexpr std::size_t iterations = batch * 8192;
using Samples = std::array<double, trials>;

double median(Samples samples) {
    std::sort(samples.begin(), samples.end());
    return samples[trials / 2];
}

double elapsed_ns(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::nano>(end - start).count();
}

[[noreturn]] void failed() {
    std::cerr << "Benchmark correctness check failed\n";
    std::exit(EXIT_FAILURE);
}

void measure_arena() {
    using namespace llc_scratch;
    PerCoreScratchPool pool(1, batch * line_bytes);
    WorkerBinding binding(pool.worker(0));
    auto& arena = *WorkerBinding::current();
    const auto first = arena.alloc<float>(16);
    if (!first || arena.reset_round() != ScratchError::none) failed();
    const auto base = reinterpret_cast<std::uintptr_t>(first.data);
    Samples bumps{}, resets{}, pairs{};
    std::uintptr_t checksum = 0;
    // Trial zero warms caches. The fences keep each operation visible to
    // the compiler without introducing synchronization between CPUs.
    for (std::size_t trial = 0; trial <= trials; ++trial) {
        const auto begin = Clock::now();
        for (std::size_t block = 0; block < iterations / batch; ++block) {
            for (std::size_t i = 0; i < batch; ++i) {
                const auto a = arena.alloc<float>(16);
                if (!a) failed();
                checksum += reinterpret_cast<std::uintptr_t>(a.data);
                std::atomic_signal_fence(std::memory_order_seq_cst);
            }
            if (arena.reset_round() != ScratchError::none) failed();
        }
        const auto after_bumps = Clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            if (arena.reset_round() != ScratchError::none) failed();
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        const auto after_resets = Clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            const auto a = arena.alloc<float>(16);
            if (!a) failed();
            checksum += reinterpret_cast<std::uintptr_t>(a.data);
            std::atomic_signal_fence(std::memory_order_seq_cst);
            if (arena.reset_round() != ScratchError::none) failed();
        }
        const auto end = Clock::now();
        if (trial) {
            bumps[trial - 1] = elapsed_ns(begin, after_bumps) / iterations;
            resets[trial - 1] = elapsed_ns(after_bumps, after_resets) / iterations;
            pairs[trial - 1] = elapsed_ns(after_resets, end) / iterations;
        }
    }
    // Each batch visits base + i * 64, and each alloc/reset pair visits base.
    // Unsigned wraparound is intentional in both address sums.
    const auto mean_offset = (batch - 1) * line_bytes / 2;
    const auto expected = (2 * base + mean_offset) * iterations * (trials + 1);
    if (checksum != expected || arena.used() != 0) failed();
    std::cout << "alloc<float>(16), reset every " << batch << "   " << median(bumps)
              << " ns/alloc\nreset_round(), empty arena          " << median(resets)
              << " ns/reset\nalloc<float>(16) + reset_round()    " << median(pairs)
              << " ns/pair\n";
}

template<std::size_t Stride>
struct alignas(Stride) Slot {
    std::atomic<float> value{0.0f};
};

template<std::size_t Stride>
double measure_updates() {
    static_assert(sizeof(Slot<Stride>) == Stride);
    // All eight packed accumulators must land on the very same line.
    alignas(128) std::array<Slot<Stride>, workers> slots{};
    Clock::time_point begin, end;
    std::barrier start(workers, [&]() noexcept { begin = Clock::now(); });
    std::barrier finish(workers, [&]() noexcept { end = Clock::now(); });
    std::array<std::jthread, workers> threads;
    for (std::size_t w = 0; w < workers; ++w) {
        threads[w] = std::jthread([&, w] {
            auto& counter = slots[w].value;
            start.arrive_and_wait();
            for (int i = 0; i < updates; ++i) {
                counter.fetch_add(1.0f, std::memory_order_relaxed);
            }
            finish.arrive_and_wait();
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    for (auto& slot : slots) {
        if (slot.value.load(std::memory_order_relaxed) != static_cast<float>(updates)) failed();
    }
    return elapsed_ns(begin, end);
}

void measure_sharing() {
    constexpr std::array strides{8, 64, 128};
    constexpr std::array functions{&measure_updates<8>, &measure_updates<64>, &measure_updates<128>};
    std::array<Samples, strides.size()> times{};
    for (std::size_t trial = 0; trial <= trials; ++trial) {
        for (std::size_t i = 0; i < strides.size(); ++i) {
            const auto layout = (trial + i) % strides.size();
            const auto time = functions[layout]();
            if (trial) times[layout][trial - 1] = time;
        }
    }
    std::cout << "\n" << workers << " threads x " << updates
              << " relaxed atomic<float> additions per thread\n"
              << "stride (B)       ms     M updates/s     vs packed\n";
    for (std::size_t layout = 0; layout < strides.size(); ++layout) {
        const auto ns = median(times[layout]);
        std::cout << std::setw(10) << strides[layout] << std::setw(9) << ns / 1e6
                  << std::setw(16) << workers * updates * 1e3 / ns
                  << std::setw(13) << median(times[0]) / ns << "x\n";
    }
}

} // namespace

int main() {
    const auto cores = llc_scratch::detect_cores();
    std::size_t domains = 1;
    for (std::size_t i = 1; i < cores.size(); ++i) {
        domains += cores[i - 1].l3 != cores[i].l3;
    }
    std::cout << std::fixed << std::setprecision(2)
              << cores.size() << " core locations, " << domains << " cache domains, "
              << trials << " timed trials (median)\n";
    measure_arena();
    measure_sharing();
}
