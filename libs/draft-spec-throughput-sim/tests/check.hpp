#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace check {

inline void require(bool result, const char* expression, const char* file, int line) {
    if (!result) {
        std::fprintf(stderr, "%s:%d check failed: %s\n", file, line, expression);
        std::abort();
    }
}

inline bool near(double x, double y, double tolerance = 1e-11) {
    return std::abs(x - y) <= tolerance * (1.0 + std::abs(y));
}

template<class Exception = std::invalid_argument, class Function>
bool throws(Function function) {
    try {
        function();
    } catch (const Exception&) {
        return true;
    }
    return false;
}

} // namespace check

// Stay active in optimized builds.
#define CHECK(...) ::check::require(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)
