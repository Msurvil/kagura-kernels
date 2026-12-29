#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace test {

inline void check(bool ok, const char* expr, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s(%d) failed %s\n", file, line, expr);
        std::exit(EXIT_FAILURE);
    }
}

inline void near(double actual, double expected, double tolerance, const char* file, int line) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::fprintf(stderr, "%s(%d) got %.17g, expected %.17g +/- %.3g\n",
                     file, line, actual, expected, tolerance);
        std::exit(EXIT_FAILURE);
    }
}

} // namespace test

#define CHECK(...) ::test::check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)
#define NEAR(a, b, eps) ::test::near((a), (b), (eps), __FILE__, __LINE__)
