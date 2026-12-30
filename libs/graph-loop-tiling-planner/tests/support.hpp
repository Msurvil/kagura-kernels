#pragma once

#include "graph_tiling/traversal.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace gt = graph_tiling;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

namespace test {
inline void check(bool ok, const char* expression, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s:%d: %s failed\n", file, line, expression);
        std::abort();
    }
}

// Binary fractions keep reference sums exact under different loop orders.
inline std::vector<float> values(std::size_t count, u32 seed) {
    std::mt19937 rng(seed);
    std::vector<float> result(count);
    for (float& x : result) x = (static_cast<float>(rng() % 33) - 16.0f) / 8.0f;
    return result;
}
} // namespace test

#define CHECK(...) ::test::check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)
