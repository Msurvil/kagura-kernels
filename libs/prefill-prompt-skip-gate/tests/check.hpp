#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace test {

inline void check(bool passed, const char* expression, const char* file, int line) {
    if (!passed) {
        std::fprintf(stderr, "%s(%d) failed %s\n", file, line, expression);
        std::abort();
    }
}

template<class Error, class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const Error&) {
        return true;
    } catch (...) {
    }
    return false;
}

template<class A, class B>
bool same(const A& a, const B& b) {
    return std::ranges::equal(a, b);
}

} // namespace test

#define CHECK(...) ::test::check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)
#define CHECK_THROWS(error, ...) CHECK(::test::throws<error>([&] { (void)(__VA_ARGS__); }))
