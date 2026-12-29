#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>

inline void require_true(bool condition, const char* message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::exit(EXIT_FAILURE);
  }
}

inline void require_near(double actual, double expected, double tolerance,
                         const char* message) {
  if (std::abs(actual - expected) > tolerance) {
    std::fprintf(stderr, "FAIL: %s (actual %.12f expected %.12f)\n", message, actual,
                 expected);
    std::exit(EXIT_FAILURE);
  }
}
