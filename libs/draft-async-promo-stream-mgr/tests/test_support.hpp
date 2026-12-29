#pragma once

#include "draft_promo/manager.hpp"

#include <cstdio>
#include <cstdlib>

namespace dp = draft_promo;

namespace test {

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s:%d: check failed: %s\n", file, line, expression);
    std::abort();
}

inline dp::Work idle(std::uint64_t ticks = 1) noexcept {
    return {[](void*, dp::Access) noexcept {}, nullptr, ticks};
}

} // namespace test

#define CHECK(expr) do { if (!(expr)) ::test::fail(#expr, __FILE__, __LINE__); } while (false)
