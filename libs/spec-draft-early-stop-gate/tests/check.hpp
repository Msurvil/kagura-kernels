#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>

inline void check_failed(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s:%d check failed [%s]\n", file, line, expression);
    std::abort();
}

#define CHECK(expr) do { if (!(expr)) check_failed(#expr, __FILE__, __LINE__); } while (false)

inline bool near(double a, double b, double tolerance = 1e-12) {
    return std::abs(a - b) <= tolerance;
}
