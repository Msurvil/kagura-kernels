#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace test {

inline void check(bool ok, const char* expression, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s(%d) failed check: %s\n", file, line, expression);
        std::abort();
    }
}

inline bool close(double actual, double expected, double tolerance = 1e-12) {
    return std::isfinite(actual) &&
           std::abs(actual - expected) <= tolerance * std::max(1.0, std::abs(expected));
}

template<class F>
bool invalid_argument(F action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

}  // namespace test

#define CHECK(expr) ::test::check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)
