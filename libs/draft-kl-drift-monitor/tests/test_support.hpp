#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace test {

inline void check(bool pass, const char* expression, const char* file, int line) {
    if (!pass) {
        std::fprintf(stderr, "%s(%d) failed %s\n", file, line, expression);
        std::abort();
    }
}

inline bool close(double actual, double expected, double tolerance = 1e-12) {
    if (std::abs(actual - expected) <= tolerance) {
        return true;
    }
    std::fprintf(stderr, "got %.17g, expected %.17g within %.4g\n", actual, expected, tolerance);
    return false;
}

template<class Function>
bool rejects(Function construct) {
    try {
        construct();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

}  // namespace test

// Remain active in Release, including in expressions with braced arrays.
#define CHECK(...) ::test::check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)
