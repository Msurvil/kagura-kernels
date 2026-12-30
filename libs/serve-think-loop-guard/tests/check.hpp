#pragma once

#include <cstdio>
#include <cstdlib>

namespace test {

inline void check(bool ok, const char* expression, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s(%d) failed %s\n", file, line, expression);
        std::abort();
    }
}

} // namespace test

#define CHECK(expr) ::test::check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)
