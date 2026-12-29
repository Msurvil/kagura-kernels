#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace test {

inline void check(bool passed, const char* expression, const char* file, int line) {
    if (!passed) {
        std::fprintf(stderr, "%s:%d: check failed: %s\n", file, line, expression);
        std::abort();
    }
}

inline bool close(double actual, double expected, double tolerance = 1e-12) {
    return std::abs(actual - expected) <= tolerance;
}

template<class Error, class Function>
bool throws(Function function) {
    try {
        function();
    } catch (const Error&) {
        return true;
    }
    return false;
}

} // namespace test

#define CHECK(...) ::test::check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)
