#pragma once

#include "reward_core/reward_core.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace tests {
inline void check(bool passed, const char* condition, const char* file, int line,
                  std::string_view context = {}) {
    if (passed) return;
    std::fprintf(stderr, "%s(%d) failed %s\n", file, line, condition);
    if (!context.empty())
        std::fprintf(stderr, "input = %.*s\n", static_cast<int>(context.size()), context.data());
    std::exit(EXIT_FAILURE);
}

inline bool close(double actual, double expected, double tolerance = 1e-13) {
    return std::isfinite(actual) && std::abs(actual - expected) <= tolerance;
}

inline bool exact(std::string_view input, reward_core::Rational expected) {
    const auto result = reward_core::evaluate(input);
    return result && result.exact && result.fraction == expected &&
           result.value == static_cast<double>(expected.numerator) /
                           static_cast<double>(expected.denominator);
}
} // namespace tests

#define CHECK(...) ::tests::check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)
#define CHECK_INPUT(context, ...) \
    ::tests::check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__, context)
