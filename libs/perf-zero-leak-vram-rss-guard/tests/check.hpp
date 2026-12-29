#pragma once

#include <cstdio>
#include <cstdlib>

// Keep checks active even with NDEBUG.
#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "%s(%d) check failed: %s\n", __FILE__, __LINE__, #expr); \
        std::abort(); \
    } \
} while (false)
