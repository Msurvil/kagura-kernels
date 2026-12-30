#pragma once

#include "graph_golden/runner.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace gg = graph_golden;

#define CHECK(...) do { \
    if (!(__VA_ARGS__)) { \
        std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #__VA_ARGS__); \
        std::exit(EXIT_FAILURE); \
    } \
} while (false)

#define THROWS_AS(type, ...) do { \
    bool caught_expected = false; \
    try { static_cast<void>(__VA_ARGS__); } \
    catch (const type&) { caught_expected = true; } \
    CHECK(caught_expected); \
} while (false)
