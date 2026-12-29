// SPDX-License-Identifier: MIT
#include <hazard_ptr_reclaimer/read_mostly_cell.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <latch>
#include <memory>
#include <shared_mutex>
#include <thread>

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t concurrent = 4;
constexpr std::size_t samples = 5;
constexpr std::uint64_t payload = 137;

template<std::size_t Readers, class Work>
double median_ns(Work work) {
    constexpr std::size_t iterations = 1'000'000 / Readers;
    std::array<double, samples> times{};
    for (double& time : times) {
        std::latch ready(Readers), start(1), finished(Readers);
        std::array<std::thread, Readers> workers;
        std::array<std::uint64_t, Readers> sums{};
        for (std::size_t i = 0; i < Readers; ++i) {
            workers[i] = std::thread([&, i] {
                work([&](auto read) {
                    std::uint64_t sum = 0;
                    for (int j = 0; j < 1000; ++j) sum += read();
                    ready.count_down();
                    start.wait();
                    for (std::size_t j = 0; j < iterations; ++j) sum += read();
                    sums[i] = sum;
                    finished.count_down();
                });
            });
        }
        ready.wait();
        const auto begin = Clock::now();
        start.count_down();
        finished.wait();
        time = std::chrono::duration<double, std::nano>(Clock::now() - begin).count()
             / static_cast<double>(iterations * Readers);
        for (auto& worker : workers) worker.join();
        for (const auto sum : sums)
            if (sum != (iterations + 1000) * payload) std::abort();
    }
    std::sort(times.begin(), times.end());
    return times[samples / 2];
}

template<class Work>
void report(const char* name, Work work) {
    const auto latency = median_ns<1>(work);
    const auto rate = 1000.0 / median_ns<concurrent>(work);
    std::cout << std::left << std::setw(22) << name << std::right
              << std::setw(12) << latency << std::setw(18) << rate << '\n';
}

template<class Domain>
void bench_domain(const char* guard_name, const char* cell_name) {
    Domain domain(concurrent);
    std::uint64_t value = payload;
    std::atomic<std::uint64_t*> source{&value};
    report(guard_name, [&](auto measure) {
        auto thread = domain.register_thread();
        measure([&] {
            typename Domain::Guard guard(thread);
            return *guard.protect(source);
        });
    });
    hpr::ReadMostlyCell<std::uint64_t, Domain> cell(
        domain, std::make_unique<std::uint64_t>(payload));
    report(cell_name, [&](auto measure) {
        auto thread = domain.register_thread();
        measure([&] { return *cell.read(thread); });
    });
}

} // namespace

int main() {
    std::cout << std::fixed << std::setprecision(2)
              << "Median of 5, read-only, 1 reader latency / 4 readers aggregate\n"
              << "Method                       ns/op         M reads/s\n";
    bench_domain<hpr::HazardDomain>("HazardGuard", "HP cell");
    bench_domain<hpr::EpochDomain>("EpochGuard", "EBR cell");
    std::shared_mutex mutex;
    auto current = std::make_unique<std::uint64_t>(payload);
    report("std::shared_mutex", [&](auto measure) {
        measure([&] {
            std::shared_lock lock(mutex);
            return *current;
        });
    });
}
