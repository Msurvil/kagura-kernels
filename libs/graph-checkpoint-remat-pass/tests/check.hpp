#pragma once

#include "remat/planner.hpp"

#include <cstdio>
#include <cstdlib>

namespace test {
inline void check(bool ok, const char* text, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s(%d) check failed: %s\n", file, line, text);
        std::abort();
    }
}
}  // namespace test

#define CHECK(...) ::test::check((__VA_ARGS__), #__VA_ARGS__, __FILE__, __LINE__)
