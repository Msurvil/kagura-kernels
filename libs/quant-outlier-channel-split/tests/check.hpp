#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace test {

[[noreturn]] inline void fail(const char* expr, const char* file, int line) {
    std::fprintf(stderr, "%s:%d failed: %s\n", file, line, expr);
    std::abort();
}

template<class Error, class Function>
bool throws(Function function) {
    try {
        function();
    } catch (const Error&) {
        return true;
    }
    return false;
}

inline bool near(double a, double b, double tolerance = 1e-12) {
    return std::abs(a - b) <= tolerance;
}

inline std::vector<float> values(std::mt19937& rng, std::size_t n) {
    std::vector<float> result(n);
    for (auto& v : result)
        v = static_cast<float>(rng() >> 8) * 0x1p-23f - 1.0f;
    return result;
}

} // namespace test

#define CHECK(expr) do { if (!(expr)) test::fail(#expr, __FILE__, __LINE__); } while (false)
