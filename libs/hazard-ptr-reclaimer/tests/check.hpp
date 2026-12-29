// SPDX-License-Identifier: MIT
#pragma once

#include <cstdio>
#include <cstdlib>

// Keep checks active in optimized builds and in worker threads.
#define CHECK(condition)                                                   \
    do {                                                                   \
        if (!(condition)) {                                                \
            std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #condition); \
            std::abort();                                                  \
        }                                                                  \
    } while (false)

template<class Exception, class Action>
void expect_throw(Action action) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    CHECK(false);
}
