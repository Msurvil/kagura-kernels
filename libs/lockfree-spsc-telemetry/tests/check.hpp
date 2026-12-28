// SPDX-License-Identifier: MIT
#pragma once

#include <cstdio>
#include <cstdlib>

#define CHECK(...) do { \
    if (!(__VA_ARGS__)) { \
        std::fprintf(stderr, "%s:%d check failed: %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
        std::abort(); \
    } \
} while (false)

#define CHECK_THROWS(error_type, ...) do { \
    bool caught_expected = false; \
    try { (void)(__VA_ARGS__); } catch (const error_type&) { caught_expected = true; } \
    CHECK(caught_expected); \
} while (false)
