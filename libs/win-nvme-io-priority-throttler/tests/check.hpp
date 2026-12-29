#pragma once

#include <cstdio>
#include <cstdlib>

// Keep assertions active in optimized test runs.
#define CHECK(expr)                                                                           \
    do {                                                                                      \
        if (!(expr)) {                                                                        \
            std::fprintf(stderr, "%s(%d) check failed: %s\n", __FILE__, __LINE__, #expr);       \
            std::abort();                                                                     \
        }                                                                                     \
    } while (false)
