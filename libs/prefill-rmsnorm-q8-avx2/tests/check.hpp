#pragma once

#include <cstdio>
#include <cstdlib>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #expr); \
        std::exit(EXIT_FAILURE); \
    } \
} while (false)

namespace test {
void allocations();
}
