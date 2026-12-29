// SPDX-License-Identifier: MIT
#include <dual_lane/scheduler.hpp>

#include <algorithm>
#include <chrono>
#include <future>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace dual_lane;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

constexpr std::size_t KiB = 1024;
constexpr std::size_t MiB = 1024 * KiB;
constexpr std::size_t prefetch = 28 * MiB;
constexpr std::size_t samples = 100;

void verify(const IoToken& token, std::size_t size) {
    const auto result = token.wait_one();
    if (result.error || result.bytes != size) {
        throw std::runtime_error("benchmark read failed");
    }
}

// The baseline sends demand to the same FIFO and locks through the drain.
double burst(Scheduler& io, bool shared, std::size_t size) {
    std::mutex batch_mutex;
    std::promise<void> submitted;
    auto ready = submitted.get_future();
    auto drain = std::async(std::launch::async, [&](std::promise<void> signal) {
        std::unique_lock lock(batch_mutex, std::defer_lock);
        if (shared) {
            lock.lock();
        }
        auto a = io.read(Lane::Background, 0, prefetch);
        auto b = io.read(Lane::Background, prefetch, prefetch);
        while (io.stats(Lane::Background).queued_requests != 0) {
            std::this_thread::yield();
        }
        signal.set_value();
        verify(a, prefetch);
        verify(b, prefetch);
    }, std::move(submitted));

    ready.get();
    const auto start = Clock::now();
    {
        std::unique_lock lock(batch_mutex, std::defer_lock);
        if (shared) {
            lock.lock();
        }
        verify(io.read(shared ? Lane::Background : Lane::Foreground, 137, size), size);
    }
    const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start);
    drain.get();
    return elapsed.count();
}

struct Measurements {
    std::vector<double> latency;
    std::uint64_t bytes{};
    std::chrono::duration<double> elapsed{};

    void record(Scheduler& io, bool shared, std::size_t size) {
        const auto start = Clock::now();
        const auto demand_ms = burst(io, shared, size);
        elapsed += Clock::now() - start;
        latency.push_back(demand_ms);
        bytes += 2 * prefetch + size;
    }

    void report(const char* name) {
        std::sort(latency.begin(), latency.end());
        const auto percentile = [&](std::size_t p) { return latency[(p * samples + 99) / 100 - 1]; };
        std::cout << std::left << std::setw(18) << name
                  << std::right << std::fixed << std::setprecision(3)
                  << std::setw(12) << percentile(50) << std::setw(12) << percentile(95)
                  << std::setw(12) << percentile(99)
                  << std::setw(12) << static_cast<double>(bytes) / elapsed.count() / 1e9 << '\n';
    }
};
} // namespace

int main() {
    try {
        Scheduler io(SimulatedDevice{100us, 100us, 500us}, Options{1, 2, 2 * prefetch, 2});
        for (int i = 0; i < 4; ++i) {
            burst(io, true, 64 * KiB);
            burst(io, false, 64 * KiB);
        }
        Measurements shared, isolated;
        for (std::size_t i = 0; i < samples; ++i) {
            const auto size = (64 * KiB) << (i % 4);
            // Pair equal sizes and reverse the order after each size cycle.
            for (bool baseline : {i % 8 < 4, i % 8 >= 4}) {
                (baseline ? shared : isolated).record(io, baseline, size);
            }
        }
        std::cout << "Simulated device, 100 bursts per mode of 2 x 28 MiB + one 64-512 KiB demand read\n"
                  << "                   p50 (ms)    p95 (ms)    p99 (ms)        GB/s\n";
        shared.report("shared FIFO+lock");
        isolated.report("isolated lanes");
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
