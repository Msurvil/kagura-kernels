#pragma once

#include <cstdio>
#include <cstdlib>

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) check failed: %s\n", file, line, expression);
    std::abort();
}

#define CHECK(expr) do { if (!(expr)) fail(#expr, __FILE__, __LINE__); } while (false)

template<class Exception, class Fn>
void expect_throw(Fn fn) {
    try {
        fn();
    } catch (const Exception&) {
        return;
    }
    fail("expected exception", __FILE__, __LINE__);
}
