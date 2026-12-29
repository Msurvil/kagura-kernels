#pragma once

#include "prefill_h2d/planner.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>

namespace test {

namespace h2d = prefill_h2d;
using U64 = std::uint64_t;
inline constexpr auto p = h2d::page_bytes;
inline constexpr h2d::HostArena arena{0, 1024 * p};

[[noreturn]] inline void fail(const char* expr, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) check failed: %s\n", file, line, expr);
    std::abort();
}

template <std::size_t N = 32, std::size_t M = 128>
struct Buffers {
    std::array<h2d::WorkspaceEntry, N> work;
    std::array<h2d::DmaOp, M> ops{};
    std::array<h2d::ScatterRemap, M> maps{};

    h2d::PlanResult run(std::span<const h2d::ExpertSlot> slots,
                        const h2d::PlanOptions& options = {}, h2d::HostArena host = arena) {
        return h2d::plan(host, slots, options, work, ops, maps);
    }
};

}  // namespace test

// Keep checks active in release builds. Variadic arguments allow aggregate values.
#define CHECK(...) do { if (!(__VA_ARGS__)) ::test::fail(#__VA_ARGS__, __FILE__, __LINE__); } while (false)
