#pragma once

#include "waterfall/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <source_location>
#include <stdexcept>

namespace test {

inline constexpr waterfall::Hardware peaks{1000.0, 100.0, 20.0, 10.0, 50.0};

inline void check(bool condition,
                  std::source_location where = std::source_location::current()) {
    if (!condition) {
        std::fprintf(stderr, "Check failed at %s:%u\n", where.file_name(),
                     static_cast<unsigned>(where.line()));
        std::abort();
    }
}

inline void near(double actual, double expected,
                 std::source_location where = std::source_location::current()) {
    const double tolerance = 1e-12 * std::max(1.0, std::abs(expected));
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::fprintf(stderr, "Expected %.17g, got %.17g\n", expected, actual);
        check(false, where);
    }
}

template<class Error = std::invalid_argument, class F>
void throws(F fn, std::source_location where = std::source_location::current()) {
    try {
        fn();
    } catch (const Error&) {
        return;
    }
    check(false, where);
}

} // namespace test
