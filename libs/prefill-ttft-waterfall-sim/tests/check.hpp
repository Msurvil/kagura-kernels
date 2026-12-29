#pragma once

#include "ttft/simulator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <source_location>
#include <stdexcept>

namespace test {

inline constexpr std::array architectures{
    ttft::Architecture::naive, ttft::Architecture::ring, ttft::Architecture::stacked};

inline void check(bool ok, std::source_location where = std::source_location::current()) {
    if (!ok) {
        std::cerr << where.file_name() << '(' << where.line() << ") check failed\n";
        std::exit(EXIT_FAILURE);
    }
}

inline void near(double actual, double expected, double tolerance = 1e-11,
                 std::source_location where = std::source_location::current()) {
    const auto error = std::abs(actual - expected);
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        error > tolerance * std::max(1.0, std::abs(expected))) {
        std::cerr.precision(17);
        std::cerr << where.file_name() << '(' << where.line() << ") expected "
                  << expected << ", got " << actual << '\n';
        std::exit(EXIT_FAILURE);
    }
}

template<class Exception = std::invalid_argument, class Action>
void rejects(Action action, std::source_location where = std::source_location::current()) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    test::check(false, where);
}

inline ttft::Config unit_config() {
    ttft::Config config;
    config.model = {1, 1, 1, 1, 1, 1'000'000, 0, 0};
    config.hardware = {0.5, 1, 0.5, 2e-9, 1e-9};
    config.zipf_exponent = 0;
    return config;
}

} // namespace test
