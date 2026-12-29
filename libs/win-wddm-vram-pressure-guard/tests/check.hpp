#pragma once

#include <cstdio>
#include <cstdlib>

namespace test {

[[noreturn]] inline void fail(const char* condition, const char* path, int line) noexcept {
    std::fprintf(stderr, "%s:%d: failed check: %s\n", path, line, condition);
    std::abort();
}

} // namespace test

// Unlike assert, these checks are active in optimized builds.
#define CHECK(...) do { if (!(__VA_ARGS__)) ::test::fail(#__VA_ARGS__, __FILE__, __LINE__); } while (false)
