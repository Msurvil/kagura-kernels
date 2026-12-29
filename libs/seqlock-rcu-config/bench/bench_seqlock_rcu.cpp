// SPDX-License-Identifier: MIT
#include <seqlock_rcu/qsbr.hpp>
#include <seqlock_rcu/seqlock.hpp>

#include "snapshot.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <shared_mutex>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {
constexpr std::size_t trials = 5;
constexpr std::size_t warmup = 10'000;
constexpr std::size_t iterations = 1'000'000;

// Consume the same 128 bytes inside each read-side critical section.
std::uint64_t consume(const Snapshot& value) {
    return std::accumulate(value.fields.begin(), value.fields.end(),
                           value.version + value.checksum);
}

template <std::size_t Readers, class Prepare>
double median_ns(const Prepare& prepare, std::uint64_t expected) {
    using Clock = std::chrono::steady_clock;
    std::array<double, trials> samples{};
    std::array<std::uint64_t, Readers> results{};
    Clock::time_point start;
    std::size_t phase = 0;
    std::barrier timer(static_cast<std::ptrdiff_t>(Readers), [&]() noexcept {
        const auto now = Clock::now();
        if (phase % 2 == 0) {
            start = now;
        } else {
            samples[phase / 2] = std::chrono::duration<double, std::nano>(now - start).count();
        }
        ++phase;
    });

    std::array<std::jthread, Readers> workers;
    for (std::size_t i = 0; i < Readers; ++i) {
        workers[i] = std::jthread([&, i] {
            prepare([&](auto read) {
                std::uint64_t total = 0;
                for (std::size_t n = 0; n < warmup; ++n) {
                    total += read();
                }
                for (std::size_t trial = 0; trial < trials; ++trial) {
                    timer.arrive_and_wait();
                    for (std::size_t n = 0; n < iterations; ++n) {
                        total += read();
                    }
                    timer.arrive_and_wait();
                }
                results[i] = total;
            });
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
    for (const auto result : results) {
        if (result != expected * (warmup + iterations * trials)) {
            throw std::runtime_error("incorrect benchmark read");
        }
    }
    std::sort(samples.begin(), samples.end());
    return samples[trials / 2];
}

template <class Prepare>
void report(std::string_view label, std::uint64_t expected, const Prepare& prepare) {
    const double latency = median_ns<1>(prepare, expected) / iterations;
    const double throughput = 4.0 * iterations * 1000.0 / median_ns<4>(prepare, expected);
    std::cout << std::left << std::setw(22) << label << std::right << std::fixed
              << std::setprecision(2) << std::setw(14) << latency
              << std::setw(22) << throughput << '\n';
}
} // namespace

int main() {
    const auto initial = Snapshot::make(42);
    const auto expected = consume(initial);
    seqlock_rcu::SeqLock<Snapshot> lock(initial);
    seqlock_rcu::QsbrDomain domain(4);
    seqlock_rcu::RcuBox<Snapshot> box(domain, std::make_unique<Snapshot>(initial));
    std::shared_mutex mutex;
    Snapshot guarded = initial;

    std::cout << "128 bytes, no writer, median of " << trials << " trials, "
              << iterations << " reads per thread per trial\n"
              << "                       1T ns/read            4T M reads/s\n";
    report("SeqLock", expected, [&](auto run) {
        run([&] { return consume(lock.read()); });
    });
    report("RcuBox + tick", expected, [&](auto run) {
        auto reader = domain.register_thread();
        run([&] {
            const auto result = consume(*box.read(reader));
            reader.quiescent_state();
            return result;
        });
    });
    report("std::shared_mutex", expected, [&](auto run) {
        run([&] {
            std::shared_lock guard(mutex);
            return consume(guarded);
        });
    });
}
