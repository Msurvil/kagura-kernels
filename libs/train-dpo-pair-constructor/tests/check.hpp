#pragma once

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

inline void check(bool ok, const char* expression, const char* file, int line) {
    if (!ok) {
        std::cerr << file << ':' << line << " check failed: " << expression << '\n';
        std::abort();
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

inline bool near(double a, double b, double tolerance = 1e-12) {
    return std::abs(a - b) <= tolerance;
}

template<class Error = std::invalid_argument, class Function>
void expect_error(Function function) {
    try {
        function();
    } catch (const Error&) {
        return;
    }
    CHECK(false);
}
