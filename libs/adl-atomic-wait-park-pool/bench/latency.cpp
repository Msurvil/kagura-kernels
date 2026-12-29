#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <adl/atomic_wait_park_pool.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace std::chrono_literals;
using clock_type = std::chrono::steady_clock;
using microseconds = std::chrono::duration<double, std::micro>;
using pool = adl::atomic_wait_park_pool;

const char* mode_name(adl::spin_mode mode) {
    switch (mode) {
    case adl::spin_mode::disabled: return "disabled";
    case adl::spin_mode::pause: return "_mm_pause";
    case adl::spin_mode::tpause: return "_tpause";
    case adl::spin_mode::yield: return "yield";
    }
    throw std::logic_error("invalid spin mode");
}

double process_seconds() {
#if defined(_WIN32)
    FILETIME created, exited, kernel, user;
    if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)) {
        throw std::runtime_error("GetProcessTimes failed");
    }
    constexpr auto ticks = [](FILETIME time) { return std::bit_cast<std::uint64_t>(time); };
    return static_cast<double>(ticks(kernel) + ticks(user)) * 1e-7;
#else
    const auto cpu = std::clock();
    if (cpu == static_cast<std::clock_t>(-1)) {
        throw std::runtime_error("process CPU clock unavailable");
    }
    return static_cast<double>(cpu) / CLOCKS_PER_SEC;
#endif
}

void idle(pool& p, const char* label) {
    std::this_thread::sleep_for(50ms); // Let the finite spin and wait handoff finish.
    if (p.parked_workers() != p.size()) {
        throw std::runtime_error("expected the worker to be parked");
    }
    const auto start = clock_type::now();
    const auto cpu_start = process_seconds();
    std::this_thread::sleep_for(2s);
    const double cpu = process_seconds() - cpu_start;
    const double elapsed = std::chrono::duration<double>(clock_type::now() - start).count();
    std::printf("%s idle: %.2f%% of one CPU (%.0f us process CPU over %.3f s)\n",
                label, 100.0 * cpu / elapsed, 1e6 * cpu, elapsed);
}

void latency(pool& p, bool hot) {
    constexpr std::size_t samples = 10'000;
    std::vector<double> times(samples);
    std::size_t registered = 0;
    if (hot) {
        p.begin_round();
    }
    for (int i = 0; i < 500; ++i) {
        p.dispatch([](std::size_t) {});
    }
    for (auto& sample : times) {
        if (!hot) {
            std::this_thread::sleep_for(100us); // Outside the measurement.
        }
        registered += p.parked_workers();
        clock_type::time_point entry;
        const auto start = clock_type::now();
        p.dispatch([&](std::size_t) { entry = clock_type::now(); });
        sample = microseconds(entry - start).count();
    }
    if (hot) {
        p.end_round();
    } else if (registered != samples) {
        throw std::runtime_error("parked run included an unregistered worker");
    }
    std::sort(times.begin(), times.end());
    auto percentile = [&](std::size_t percent) { return times[percent * samples / 100 - 1]; };
    std::printf("%-10s p50 %.3f us   p95 %.3f us   p99 %.3f us   parked before %zu/%zu\n",
                hot ? "round-hot" : "parked", percentile(50), percentile(95), percentile(99),
                registered, samples);
}
} // namespace

int main() {
    try {
        pool p(1);
        std::printf("One worker, %s, dispatch to callback entry\n", mode_name(p.mode()));
        latency(p, true);
        latency(p, false);
        idle(p, "Closed round");
        p.begin_round();
        idle(p, "Open round");
        p.end_round();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
