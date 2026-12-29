#include "rdtscp_prof/clock.hpp"

#ifdef RDTSCP_PROF_X64
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <thread>

#ifndef _MSC_VER
#include <cpuid.h>
#endif
#endif

namespace rdtscp_prof {
namespace {

#ifdef RDTSCP_PROF_X64
bool has_rdtscp() noexcept {
    constexpr unsigned leaf = 0x80000001u;
    constexpr unsigned mask = 1u << 27;
#ifdef _MSC_VER
    int regs[4]{};
    __cpuid(regs, static_cast<int>(0x80000000u));
    if (static_cast<unsigned>(regs[0]) < leaf) {
        return false;
    }
    __cpuid(regs, static_cast<int>(leaf));
    return (static_cast<unsigned>(regs[3]) & mask) != 0;
#else
    unsigned a, b, c, d;
    return __get_cpuid(leaf, &a, &b, &c, &d) && (d & mask) != 0;
#endif
}

using Monotonic = std::chrono::steady_clock;

struct Sample {
    Monotonic::time_point time;
    std::uint64_t ticks;
};

Sample sample() noexcept {
    // Use the tightest bracket to reduce skew from interrupts and clock calls.
    auto shortest = std::numeric_limits<std::uint64_t>::max();
    Sample best{};
    for (int attempt = 0; attempt < 7; ++attempt) {
        const auto before = detail::read_ticks(true);
        const auto time = Monotonic::now();
        const auto after = detail::read_ticks(true);
        if (after >= before && after - before < shortest) {
            shortest = after - before;
            best = {time, before + shortest / 2};
        }
    }
    return best;
}

double measure_rate(std::chrono::milliseconds interval) noexcept {
    const Sample begin = sample();
    std::this_thread::sleep_for(interval);
    const Sample end = sample();
    const double ns = std::chrono::duration<double, std::nano>(end.time - begin.time).count();
    if (ns <= 0 || begin.ticks == 0 || end.ticks <= begin.ticks) {
        return 0;
    }
    return static_cast<double>(end.ticks - begin.ticks) / ns;
}
#endif

ClockInfo calibrate() noexcept {
#ifdef RDTSCP_PROF_X64
    using namespace std::chrono_literals;
    if (has_rdtscp()) {
        std::array<double, 5> rates{};
        for (auto& rate : rates) {
            rate = measure_rate(3ms);
        }
        std::sort(rates.begin(), rates.end());
        const double median = rates[2];
        if (median > 0 && rates[3] - rates[1] <= 0.005 * median) {
            const double error = std::abs(measure_rate(8ms) / median - 1.0);
            if (error <= 0.005) {
                return {median, error, true};
            }
        }
    }
#endif
    return {1.0, 0.0, false};
}

} // namespace

const ClockInfo& clock_info() noexcept {
    static const ClockInfo info = calibrate();
    return info;
}

} // namespace rdtscp_prof
