#pragma once

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace test {

inline void check(bool ok, const char* expression, const char* file, int line) {
    if (!ok) {
        std::cerr << file << ':' << line << " failed: " << expression << '\n';
        std::exit(EXIT_FAILURE);
    }
}

inline bool near(double x, double y, double tolerance = 1e-6) {
    return std::abs(x - y) <= tolerance;
}

template<class F>
bool rejects(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (const std::overflow_error&) {
        return true;
    }
    return false;
}

} // namespace test

#define CHECK(expr) ::test::check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)
#define REJECT(expr) CHECK(::test::rejects([&] { (void)(expr); }))
