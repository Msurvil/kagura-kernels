#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace test {

inline void check(bool passed, const char* expression, const char* file, int line) {
    if (!passed) {
        std::cerr << file << '(' << line << ") failed " << expression << '\n';
        std::exit(EXIT_FAILURE);
    }
}

#define CHECK(expr) ::test::check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

template<class Exception, class F>
void throws(F function) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }
    CHECK(false);
}

inline bool near(double a, double b, double tolerance = 1e-14) {
    return std::abs(a - b) <= tolerance * std::max({1.0, std::abs(a), std::abs(b)});
}

inline bool same(double a, double b) {
    return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

inline std::uint64_t draw(std::uint64_t& state) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return state;
}

} // namespace test
