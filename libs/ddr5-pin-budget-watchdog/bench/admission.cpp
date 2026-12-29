#include <ddr5/pin_budget.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

using namespace ddr5;
using Clock = std::chrono::steady_clock;
constexpr std::size_t iterations = 1'000'000;
constexpr std::size_t batches = 9;

template<class Operation>
double measure(const char* name, std::size_t expected_pins, Operation operation) {
    std::array<double, batches> times{};
    // Warm up once, then time batches. Consume and verify every decision.
    for (std::size_t batch = 0; batch <= batches; ++batch) {
        std::size_t pins = 0;
        std::size_t pages = 0;
        const auto start = Clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            const auto tier = operation(i);
            pins += tier == Tier::pinned;
            pages += tier == Tier::pageable;
        }
        const auto elapsed = Clock::now() - start;
        if (pins != expected_pins || pages != iterations - expected_pins) {
            std::fprintf(stderr, "Unexpected decisions in %s\n", name);
            std::exit(2);
        }
        if (batch != 0) {
            times[batch - 1] =
                std::chrono::duration<double, std::nano>(elapsed).count() / iterations;
        }
    }
    std::sort(times.begin(), times.end());
    const double median = times[batches / 2];
    std::printf("%-27s %7.2f ns/op   [%.2f, %.2f]\n", name, median, times.front(), times.back());
    return median;
}

constexpr Bytes request(std::size_t i) noexcept {
    return (i % 8 + 1) * gib; // Half fit the 4 GiB pin cap, all fit the RAM budget.
}

} // namespace

int main() {
    MockProbe probe({16 * gib, 12 * gib});
    Watchdog w(probe, {0.25, 1, 0.125, std::chrono::seconds{60}});
    std::printf("Single thread, %zu x %zu calls, median [min, max]\n", batches, iterations);
    const auto pinned = measure("check (pinned)", iterations, [&](std::size_t i) {
        return w.check(4096 + i % 4096).tier;
    });
    const auto mixed = measure("check (50% pageable)", iterations / 2, [&](std::size_t i) {
        return w.check(request(i)).tier;
    });
    measure("acquire + release (mixed)", iterations / 2, [&](std::size_t i) {
        auto lease = w.acquire(request(i));
        return lease.decision().tier;
    });
    const auto stats = w.stats();
    if (stats.pinned_bytes || stats.pageable_bytes || stats.pinned_leases || stats.pageable_leases) {
        return 2;
    }
    if (pinned >= 100.0 || mixed >= 100.0) {
        std::fputs("Admission median exceeded the sub-100 ns target\n", stderr);
        return 1;
    }
    return 0;
}
