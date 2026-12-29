#pragma once

#include <mixed_kld/gate.hpp>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace test {

[[noreturn]] inline void fail(const char* file, int line, const char* expr) {
    std::cerr << file << ':' << line << " check failed: " << expr << '\n';
    std::exit(1);
}

inline void near(double actual, double expected, double tolerance,
                 const char* file, int line, const char* expr) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::cerr << std::setprecision(17) << actual << " vs " << expected
                  << " with tolerance " << tolerance << '\n';
        fail(file, line, expr);
    }
}

template<class Error>
void throws(auto fn, const char* file, int line, const char* expr) {
    try {
        fn();
    } catch (const Error&) {
        return;
    } catch (...) {
        fail(file, line, "unexpected exception type");
    }
    fail(file, line, expr);
}

inline void backends(auto run) {
    run(mixed_kld::Backend::scalar);
    if (mixed_kld::avx2_available()) run(mixed_kld::Backend::avx2);
}

} // namespace test

#define CHECK(expr) do { if (!(expr)) test::fail(__FILE__, __LINE__, #expr); } while (false)
#define NEAR(actual, expected, tol) test::near((actual), (expected), (tol), __FILE__, __LINE__, #actual)
#define THROWS(type, expr) test::throws<type>([&] { (void)(expr); }, __FILE__, __LINE__, #expr)
