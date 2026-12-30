#pragma once

#include <admission/controller.hpp>

#include <cstdio>
#include <cstdlib>

namespace test {

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) check failed -> %s\n", file, line, expression);
    std::abort();
}

inline admission::Config config() {
    admission::Config c;
    c.max_kv_pages = 100;
    c.high_watermark = 80;
    c.low_watermark = 50;
    c.max_concurrency = 4;
    c.max_queue_depth = 4;
    c.aging_interval_ms = 10;
    return c;
}

} // namespace test

#define CHECK(expr) do { if (!(expr)) ::test::fail(#expr, __FILE__, __LINE__); } while (false)
