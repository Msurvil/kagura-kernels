#pragma once

#include "draft_accept/tuner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace test {

inline void check(bool passed, const char* expression, const char* file, int line) {
    if (!passed) {
        std::fprintf(stderr, "%s:%d failed: %s\n", file, line, expression);
        std::abort();
    }
}

inline bool near(double actual, double expected, double tolerance = 2e-13) {
    return std::abs(actual - expected) <= tolerance * std::max(1.0, std::abs(expected));
}

inline draft_accept::AcceptanceProfile profile(double probability) {
    draft_accept::AcceptanceProfile rates{};
    rates.fill(probability);
    return rates;
}

inline draft_accept::RoundTiming timing(const draft_accept::TrackerConfig& config,
                                        std::size_t width) {
    return {width, config.draft_ms_per_token * static_cast<double>(width - 1),
            config.verify_ms[width - 1]};
}

inline draft_accept::TunerConfig tiered_config() {
    draft_accept::TunerConfig config;
    config.tracker.draft_ms_per_token = 0.08;
    config.tracker.verify_ms = {1.00, 1.18, 1.18, 1.30, 1.30, 1.42, 1.42, 1.42,
                                1.66, 1.66, 1.66, 1.66, 1.90, 1.90, 1.90, 1.90};
    return config;
}

}  // namespace test

#define CHECK(expr) ::test::check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)
