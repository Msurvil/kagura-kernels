#pragma once

#include "imatrix/codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>

namespace test {

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::cerr << file << '(' << line << ") check failed: " << expression << '\n';
    std::abort();
}

template<class E, class F>
void throws(F&& action, const char* expression, const char* file, int line) {
    try {
        action();
    } catch (const E&) {
        return;
    }
    test::fail(expression, file, line);
}

inline bool close(double a, double b, double tolerance = 1e-12) {
    return std::abs(a - b) <= tolerance * std::max({1.0, std::abs(a), std::abs(b)});
}

inline bool same(std::span<const double> a, std::span<const double> b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](double x, double y) {
        return std::bit_cast<std::uint64_t>(x) == std::bit_cast<std::uint64_t>(y);
    });
}

inline std::vector<imatrix::Backend> backends() {
    std::vector<imatrix::Backend> values{imatrix::Backend::scalar, imatrix::Backend::automatic};
    if (imatrix::avx2_available()) values.push_back(imatrix::Backend::avx2);
    return values;
}

} // namespace test

#define CHECK(...) do { if (!(__VA_ARGS__)) test::fail(#__VA_ARGS__, __FILE__, __LINE__); } while (false)
#define EXPECT_THROW(type, ...) test::throws<type>([&] { (void)(__VA_ARGS__); }, #__VA_ARGS__, __FILE__, __LINE__)
