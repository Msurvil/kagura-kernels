// SPDX-License-Identifier: MIT
#pragma once

#include <cstdio>
#include <cstdlib>

#define CHECK(expr) do {                                                     \
    if (!(expr)) {                                                           \
        std::fprintf(stderr, "Check failed at line %d: %s\n", __LINE__, #expr); \
        std::abort();                                                        \
    }                                                                        \
} while (false)
