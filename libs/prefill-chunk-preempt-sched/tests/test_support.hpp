#pragma once

#include "preempt_sched/scheduler.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace ps = preempt_sched;
using namespace std::chrono_literals;

namespace test_support {

inline void check(bool ok, const char* expr, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s(%d) failed check %s\n", file, line, expr);
        std::abort();
    }
}

template<class Error = std::invalid_argument, class F>
bool throws(F action) {
    try {
        action();
    } catch (const Error&) {
        return true;
    }
    return false;
}

} // namespace test_support

#define CHECK(expr) ::test_support::check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)
