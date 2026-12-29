#pragma once

#include "prefill_io/timeline.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace test {

[[noreturn]] inline void fail(const char* file, int line, const char* expr) {
    std::fprintf(stderr, "%s(%d) check failed: %s\n", file, line, expr);
    std::abort();
}

inline bool equal_ids(std::span<const std::size_t> ids,
                      std::initializer_list<std::size_t> expected) {
    return std::ranges::equal(ids, expected);
}

struct Generator {
    std::uint32_t seed;
    std::uint32_t next(std::uint32_t bound) noexcept {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed % bound;
    }
};

} // namespace test

#define CHECK(...) do { if (!(__VA_ARGS__)) ::test::fail(__FILE__, __LINE__, #__VA_ARGS__); } while (false)
