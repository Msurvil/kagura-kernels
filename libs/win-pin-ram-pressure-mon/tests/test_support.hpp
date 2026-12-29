#pragma once

#include "pin_mon/pin_budget_controller.hpp"

#include <cstdio>
#include <cstdlib>
#include <source_location>

namespace test {

inline void check(bool condition,
                  const std::source_location& where = std::source_location::current()) {
    if (!condition) {
        std::fprintf(stderr, "Check failed in %s at %s(%u)\n", where.function_name(),
                     where.file_name(), static_cast<unsigned>(where.line()));
        std::abort();
    }
}

constexpr pin_mon::HostRamSample ram(std::uint64_t available,
                                     std::uint64_t commit_free = 128 * pin_mon::GiB,
                                     std::uint64_t observed_pins = 0) {
    constexpr auto limit = 128 * pin_mon::GiB;
    return {96 * pin_mon::GiB, available, limit, limit - commit_free, observed_pins};
}

} // namespace test
