// SPDX-License-Identifier: MIT
#pragma once

#include <cstdio>
#include <cstdlib>

// Keep all checks active in Release, including the randomized invariants.
#define CHECK(condition) do { \
    if (!(condition)) { \
        std::fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #condition); \
        std::abort(); \
    } \
} while (false)
