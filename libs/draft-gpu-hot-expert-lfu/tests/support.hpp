#pragma once

#include "hot_lfu/cache.hpp"

#include <cstdio>
#include <cstdlib>

namespace test {

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) check failed: %s\n", file, line, expression);
    std::abort();
}

template<class Exception, class Function>
bool throws(Function fn) {
    try {
        fn();
    } catch (const Exception&) {
        return true;
    }
    return false;
}

inline int one(hot_lfu::Cache& cache, int expert) {
    int slot = -2;
    cache.probe_batch({&expert, 1}, {&slot, 1}, {});
    return slot;
}

}  // namespace test

#define CHECK(...) do { if (!(__VA_ARGS__)) ::test::fail(#__VA_ARGS__, __FILE__, __LINE__); } while (false)
