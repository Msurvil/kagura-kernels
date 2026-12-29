// SPDX-License-Identifier: MIT
#pragma once

#include <cstdio>
#include <cstdlib>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "%s:%d failed: %s\n", __FILE__, __LINE__, #expr); \
        std::exit(EXIT_FAILURE); \
    } \
} while (false)

void check_exp_avx2();
void check_allocations();
