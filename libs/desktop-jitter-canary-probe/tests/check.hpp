#pragma once

#include "jitter_canary/probe.hpp"

#include <cstdio>
#include <cstdlib>

namespace test_support {

inline void check(bool ok, const char* expression, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s:%d failed check %s\n", file, line, expression);
        std::abort();
    }
}

#define CHECK(expr) ::test_support::check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

inline void feed(jitter_canary::JitterCanaryProbe& probe, std::uint64_t jitter,
                 std::uint32_t count = 1) {
    for (std::uint32_t i = 0; i < count; ++i) {
        CHECK(probe.inject_jitter(jitter));
    }
}

} // namespace test_support
