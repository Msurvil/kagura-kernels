#pragma once

#include "mxfp4/selector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>

namespace test {

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s:%d: failed: %s\n", file, line, expression);
    std::abort();
}

inline bool near(double x, double y, double tolerance = 1e-12) {
    return std::abs(x - y) <= tolerance * std::max({1.0, std::abs(x), std::abs(y)});
}

inline bool matches(mxfp4::Selection selection, std::initializer_list<mxfp4::ExpertKey> keys) {
    return std::ranges::equal(selection.promoted, keys);
}

template<class Error = std::invalid_argument, class Operation>
bool throws(Operation operation) {
    try {
        operation();
    } catch (const Error&) {
        return true;
    }
    return false;
}

} // namespace test

#define CHECK(expr) ((expr) ? static_cast<void>(0) : test::fail(#expr, __FILE__, __LINE__))
