#pragma once

#include <cstdio>
#include <cstdlib>

namespace test {

[[noreturn]] inline void fail(const char* file, int line, const char* expression) {
    std::fprintf(stderr, "%s(%d) check failed: %s\n", file, line, expression);
    std::abort();
}

template<class Exception, class F>
bool throws(F&& action) {
    try {
        action();
    } catch (const Exception&) {
        return true;
    }
    return false;
}

} // namespace test

#define CHECK(expr) do { if (!(expr)) ::test::fail(__FILE__, __LINE__, #expr); } while (false)
