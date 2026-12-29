#pragma once

#include "xmm_lut/gemv.hpp"

#include <cstdio>
#include <cstdlib>

namespace test {

[[noreturn]] inline void fail(const char* condition, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) failed  %s\n", file, line, condition);
    std::abort();
}

} // namespace test

#define CHECK(...) do { if (!(__VA_ARGS__)) ::test::fail(#__VA_ARGS__, __FILE__, __LINE__); } while (false)
