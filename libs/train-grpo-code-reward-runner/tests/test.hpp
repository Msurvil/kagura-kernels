#pragma once

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace test {

inline void check(bool ok, const char* condition, const char* file, int line) {
    if (!ok) {
        std::cerr << file << '(' << line << ") failed: " << condition << '\n';
        std::exit(1);
    }
}

inline bool near(double actual, double expected, double tolerance = 1e-12) {
    return std::abs(actual - expected) <= tolerance;
}

template<class F>
bool invalid(F operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

} // namespace test

#define CHECK(expr) ::test::check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)
