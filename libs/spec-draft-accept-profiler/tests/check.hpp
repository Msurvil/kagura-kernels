#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

// Keep checks active under NDEBUG.
#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "%s(%d) check failed: %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
    std::exit(EXIT_FAILURE); \
} } while (false)

inline bool near(double actual, double expected, double tolerance = 1e-13) {
    return std::abs(actual - expected) <= tolerance * std::max(1.0, std::abs(expected));
}
