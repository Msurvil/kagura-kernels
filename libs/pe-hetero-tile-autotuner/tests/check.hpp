#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace test {

inline void check(bool ok, const char* expr, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s(%d) failed check: %s\n", file, line, expr);
        std::abort();
    }
}

inline bool close(double a, double b, double tolerance = 1e-10) {
    return std::abs(a - b) <= tolerance;
}

template<class Function>
bool rejects(Function run) {
    try {
        run();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

} // namespace test

#define CHECK(expr) ::test::check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)
