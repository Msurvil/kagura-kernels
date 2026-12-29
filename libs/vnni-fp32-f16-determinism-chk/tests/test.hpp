#pragma once

#include "parity/parity.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace test {
[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) check failed: %s\n", file, line, expression);
    std::abort();
}

template<class Fn>
bool rejects(Fn&& fn) {
    try { fn(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

inline bool close(double a, double b, double tolerance = 1.e-12) {
    return std::abs(a - b) <= tolerance;
}
inline bool same_bits(float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}
} // namespace test

#define CHECK(expr) do { if (!(expr)) test::fail(#expr, __FILE__, __LINE__); } while (false)
