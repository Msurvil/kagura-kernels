#pragma once

#include <cstdio>
#include <cstdlib>

namespace test {

inline void check(bool passed, const char* expression, const char* file, int line) {
    if (!passed) {
        std::fprintf(stderr, "%s:%d: check failed: %s\n", file, line, expression);
        std::abort();
    }
}

template<class Exception, class Action>
void expect_throw(Action action) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    test::check(false, "expected exception", __FILE__, __LINE__);
}

} // namespace test

#define CHECK(expr) ::test::check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)
