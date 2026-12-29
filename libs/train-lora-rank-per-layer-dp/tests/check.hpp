#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>

namespace test {

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::cerr << file << '(' << line << ") failed: " << expression << '\n';
    std::abort();
}

inline bool close(double x, double y, double tolerance = 1e-10) {
    return std::abs(x - y) <= tolerance * std::max({1.0, std::abs(x), std::abs(y)});
}

template<class Exception, class Function>
bool throws(Function call) {
    try {
        call();
    } catch (const Exception&) {
        return true;
    }
    return false;
}

} // namespace test

#define CHECK(expr) do { if (!(expr)) test::fail(#expr, __FILE__, __LINE__); } while (false)
