// SPDX-License-Identifier: MIT
#include "report.hpp"

#include <cstdlib>
#include <thread>

int main() {
    using namespace doorbell;
    constexpr std::uint64_t warmup = 1000;
    constexpr std::uint64_t measured = 100'000;
    constexpr std::uint64_t stop = warmup + measured + 1;
    alignas(64) std::atomic<std::uint64_t> request{0};
    DoorbellSlot slot;
    AdaptiveWaiter waiter(slot);
    LatencyHistogram round_trips;
    std::thread producer([&] {
        std::uint64_t last = 0;
        for (;;) {
            const auto next = request.load(std::memory_order_acquire);
            if (next == stop) return;
            if (next != last) {
                slot.publish(next, ~next);
                last = next;
            }
        }
    });

    bool ok = true;
    for (std::uint64_t i = 1; i < stop; ++i) {
        if (i == warmup + 1) waiter.reset_diagnostics();
        const auto start = bench::Clock::now();
        request.store(i, std::memory_order_release);
        const auto status = waiter.wait_until(i, 1'000'000);
        const auto elapsed = bench::elapsed_ns(start);
        if (status != WaitStatus::Ready || slot.payload.load(std::memory_order_relaxed) != ~i) {
            std::cerr << "Host handoff failed at " << i << '\n';
            ok = false;
            break;
        }
        if (i > warmup) round_trips.record(elapsed);
    }
    request.store(stop, std::memory_order_release);
    producer.join();
    bench::report(round_trips, waiter);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
