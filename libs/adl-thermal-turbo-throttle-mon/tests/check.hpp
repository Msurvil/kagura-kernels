// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #expr); \
    std::exit(EXIT_FAILURE); \
} } while (false)

inline bool near(double actual, double expected, double tolerance = 1e-12) {
    return std::abs(actual - expected) <= tolerance * (1.0 + std::abs(expected));
}

template<class Function>
void invalid_argument(Function fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    CHECK(false);
}
