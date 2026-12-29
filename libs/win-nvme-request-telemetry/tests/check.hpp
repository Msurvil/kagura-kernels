#pragma once

#include "nvme_telemetry/record.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace test {

[[noreturn]] inline void fail(const char* file, int line, const char* expression) {
    std::fprintf(stderr, "%s(%d) check failed: %s\n", file, line, expression);
    std::abort();
}

#define CHECK(expr) do { if (!(expr)) test::fail(__FILE__, __LINE__, #expr); } while (false)

template<class Exception, class Action>
void expect_throw(Action action) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    fail(__FILE__, __LINE__, "expected exception");
}

inline bool close(double actual, double expected) {
    return std::abs(actual - expected) <= 1e-12 * (1.0 + std::abs(expected));
}

inline constexpr auto limit = (std::numeric_limits<std::uint64_t>::max)();

constexpr nvme_telemetry::IoRequestRecord request(std::uint64_t id,
                                                 std::uint64_t start = 0,
                                                 std::uint64_t step = 10) {
    return {id, start, start + step, start + step * 2, start + step * 3, start + step * 4,
            100, 4, 0x3456, 0x789a, nvme_telemetry::IoRequestRecord::complete_mask};
}

} // namespace test
