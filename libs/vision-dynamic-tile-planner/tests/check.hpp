#pragma once

#include "vision_tiles/planner.hpp"

#include <cstdio>
#include <cstdlib>

namespace test {

[[noreturn]] inline void fail(const char* condition, const char* file, int line) {
    std::fprintf(stderr, "%s:%d: check failed: %s\n", file, line, condition);
    std::abort();
}

} // namespace test

// Keep checks enabled in optimized builds, including expressions with braced values.
#define CHECK(...) do { if (!(__VA_ARGS__)) ::test::fail(#__VA_ARGS__, __FILE__, __LINE__); } while (false)

namespace vt = vision_tiles;
