#pragma once

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace test {

[[noreturn]] inline void fail(const char* file, int line, const char* expression) {
    std::fprintf(stderr, "%s(%d) failed  %s\n", file, line, expression);
    std::abort();
}

template<class Function>
bool invalid(Function run) {
    try {
        run();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

} // namespace test

#define CHECK(expr) do { if (!(expr)) ::test::fail(__FILE__, __LINE__, #expr); } while (false)
