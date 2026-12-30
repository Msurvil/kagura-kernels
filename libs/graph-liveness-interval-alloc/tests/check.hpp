#pragma once

#include <gla/planner.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>

namespace test {

[[noreturn]] inline void fail(const char* expr, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) failed %s\n", file, line, expr);
    std::abort();
}

#define CHECK(...) do { if (!(__VA_ARGS__)) ::test::fail(#__VA_ARGS__, __FILE__, __LINE__); } while (false)

inline void verify(std::span<const gla::Interval> ranges, std::span<const std::size_t> offsets,
                   const gla::Result& result) {
    CHECK(result.status == gla::Status::ok);
    std::size_t peak = 0, bound = 0, alignment = 1;
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        const auto& t = ranges[i];
        if (!t.bytes) {
            CHECK(offsets[i] == 0);
            continue;
        }
        CHECK(offsets[i] % t.alignment == 0);
        CHECK(offsets[i] <= std::numeric_limits<std::size_t>::max() - t.bytes);
        alignment = std::max(alignment, t.alignment);
        peak = std::max(peak, offsets[i] + t.bytes);
        std::size_t live = 0;
        for (std::size_t j = 0; j < ranges.size(); ++j) {
            const auto& u = ranges[j];
            if (u.first <= t.first && t.first <= u.last) live += u.bytes;
            if (j >= i || !u.bytes || t.first > u.last || u.first > t.last) continue;
            CHECK(offsets[i] + t.bytes <= offsets[j] || offsets[j] + u.bytes <= offsets[i]);
        }
        bound = std::max(bound, live);
    }
    CHECK(result.lower_bound == bound && result.peak_bytes == peak && peak >= bound);
    CHECK(result.alignment == alignment);
    CHECK(peak != bound || result.optimal);
}

} // namespace test
