#pragma once

#include "wddm/timing.hpp"

#include <algorithm>
#include <charconv>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace bench {

inline std::size_t argument(std::string_view text) {
    std::size_t value{};
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !value)
        throw std::invalid_argument("expected a positive integer");
    return value;
}

template<class T, std::size_t N>
T median(std::array<T, N> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[N / 2];
}

inline const char* name(wddm::Mode mode) {
    return mode == wddm::Mode::query ? "query" : "graph";
}

inline void header(bool bandwidth) {
    std::cout << "mode    K   submit_ns    poll_ns    polls   busy_ns    idle_ns"
                 "    max_gap_ns     wall_ns";
    if (bandwidth) std::cout << "     GB/s";
    std::cout << '\n';
}

inline void row(wddm::Plan plan, const wddm::Measurement& m, std::size_t elements = 0) {
    std::cout << name(plan.mode) << std::setw(4) << plan.interval << std::setw(12) << m.submit_ns
              << std::setw(11) << m.polling_ns << std::setw(9) << m.polls
              << std::setw(10) << m.gpu.busy_ns << std::setw(11) << m.gpu.idle_ns
              << std::setw(14) << m.gpu.max_gap_ns << std::setw(12) << m.wall_ns;
    if (elements) {
        const double bytes = 2.0 * sizeof(float) * static_cast<double>(elements) * wddm::layer_count;
        std::cout << std::fixed << std::setprecision(2) << std::setw(9) << bytes / static_cast<double>(m.wall_ns);
    }
    std::cout << '\n';
}

inline void report(const wddm::Tuner& tuner) {
    const auto print = [](const char* label, wddm::Recommendation best) {
        std::cout << label << ' ' << name(best.plan.mode) << " K=" << best.plan.interval
                  << " wall_ns=" << best.median_wall_ns << '\n';
    };
    print("best query-only", tuner.best(wddm::Mode::query).value());
    print("best graph-only", tuner.best(wddm::Mode::graph).value());
    print("recommended", tuner.best().value());
}

} // namespace bench
