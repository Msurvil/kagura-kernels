#pragma once

#include "draft_reject/sampler.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace dr = draft_reject;

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "%s:%d failed: %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
    std::exit(EXIT_FAILURE); \
} } while (false)

namespace test {

inline dr::Distribution row(std::initializer_list<double> weights) {
    return dr::Distribution(std::span<const double>(weights.begin(), weights.size()));
}

inline bool near(double x, double y, double tolerance = 1e-14) {
    return std::abs(x - y) <= tolerance;
}

template<typename Error, typename F>
void expect_throw(F&& operation) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    CHECK(false && "expected an exception");
}

inline constexpr double infinity = std::numeric_limits<double>::infinity();
inline constexpr double nan = std::numeric_limits<double>::quiet_NaN();
inline constexpr double tiny = std::numeric_limits<double>::denorm_min();
inline constexpr double huge = std::numeric_limits<double>::max();

} // namespace test
