#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>

namespace test {

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) check failed: %s\n", file, line, expression);
    std::abort();
}

template<class Exception, class F>
bool throws(F&& fn) {
    try {
        std::forward<F>(fn)();
    } catch (const Exception&) {
        return true;
    }
    return false;
}

inline bool near(double a, double b) {
    return std::abs(a - b) < 1e-12;
}

} // namespace test

#define CHECK(expr) do { if (!(expr)) test::fail(#expr, __FILE__, __LINE__); } while (false)
