#pragma once

#include <evict_shield/slot_manager.hpp>

#include <cstdio>
#include <cstdlib>

namespace test {

[[noreturn]] inline void fail(const char* file, int line, const char* expression) {
    std::fprintf(stderr, "%s:%d: check failed: %s\n", file, line, expression);
    std::abort();
}

}  // namespace test

// Remain active in Release builds and evaluate the expression only once.
#define CHECK(expression) \
    do { \
        if (!(expression)) { \
            ::test::fail(__FILE__, __LINE__, #expression); \
        } \
    } while (false)
