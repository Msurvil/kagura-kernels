#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace test {

inline std::uint64_t trial = 0;

[[noreturn]] inline void fail(const char* file, int line, const char* expression) {
    std::fprintf(stderr, "%s:%d (trial %llu) failed: %s\n", file, line,
                 static_cast<unsigned long long>(trial), expression);
    std::abort();
}

} // namespace test

// These checks stay active in Release builds.
#define CHECK(expr) ((expr) ? static_cast<void>(0) : ::test::fail(__FILE__, __LINE__, #expr))
