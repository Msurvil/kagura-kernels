#pragma once

#include "wpk/pack.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace test {

using Bytes = std::vector<std::byte>;
inline constexpr std::array widths{1u, 3u, 8u, 16u, 17u, 32u, 34u, 50u, 64u, 66u, 82u, 128u, 144u, 191u};
inline constexpr std::array factors{2u, 4u, 8u};

[[noreturn]] inline void fail(const char* condition, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) check failed: %s\n", file, line, condition);
    std::abort();
}

#define CHECK(expr) do { if (!(expr)) ::test::fail(#expr, __FILE__, __LINE__); } while (false)

inline wpk::Layout layout(wpk::Shape s) {
    wpk::Layout l{};
    CHECK(wpk::describe(s, l) == wpk::Status::ok);
    return l;
}

inline void fill_bytes(std::span<std::byte> data, std::uint32_t seed = 47) {
    for (auto& v : data) {
        seed = seed * 1664525u + 1013904223u;
        v = static_cast<std::byte>(seed >> 24);
    }
}

} // namespace test
