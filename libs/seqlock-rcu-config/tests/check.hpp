// SPDX-License-Identifier: MIT
#pragma once

#include <cstdio>
#include <cstdlib>

// Keep test assertions enabled in optimized builds.
#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__,       \
                         #condition);                                           \
            std::abort();                                                       \
        }                                                                       \
    } while (false)
