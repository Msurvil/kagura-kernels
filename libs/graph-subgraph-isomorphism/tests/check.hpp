#pragma once

#include <gsi/matcher.hpp>

#include <cstdio>
#include <cstdlib>

namespace test {

inline void check(bool passed, const char* expression, const char* file, int line) {
    if (!passed) {
        std::fprintf(stderr, "%s(%d) failed: %s\n", file, line, expression);
        std::abort();
    }
}

template<class Exception, class Action>
bool throws(Action&& action) {
    try {
        action();
    } catch (const Exception&) {
        return true;
    }
    return false;
}

} // namespace test

#define CHECK(expr) ::test::check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)
