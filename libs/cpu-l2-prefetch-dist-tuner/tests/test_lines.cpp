#include "check.hpp"

#include <limits>

namespace lp = l2prefetch;

static_assert(lp::line_pattern(17).crossing_rate() == 0.25);
static_assert(lp::line_pattern(50).mean_lines() == 1.75);
static_assert(lp::line_pattern(66).mean_lines() == 2.0);
static_assert(lp::line_pattern(82).mean_lines() == 2.25);
static_assert(lp::line_pattern(144).mean_lines() == 3.0);
static_assert(lp::lines_per_block(63, 144) == 4);

int main() {
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    CHECK(lp::lines_per_block(max, max) == max / 64 + 2);
    CHECK(lp::lines_per_block(max, 0) == 0);
    CHECK(lp::lines_per_block(1, 63) == 1);
    CHECK(lp::lines_per_block(1, 64) == 2);
    for (auto stride : lp::block_strides) {
        for (std::size_t base = 0; base < 64; ++base) {
            const auto pattern = lp::line_pattern(stride, base);
            std::size_t crossings = 0;
            std::size_t touches = 0;
            std::size_t count = 0;
            do {
                const auto start = base + count * stride;
                const auto lines = (start + stride - 1) / 64 - start / 64 + 1;
                CHECK(lp::lines_per_block(start, stride) == lines);
                crossings += lines > 1;
                touches += lines;
                ++count;
            } while (count * stride % 64 != 0);
            CHECK(pattern.period == count);
            CHECK(pattern.crossing_blocks == crossings);
            CHECK(pattern.line_touches == touches);
        }
        CHECK(lp::line_pattern(stride, max).line_touches == lp::line_pattern(stride, 63).line_touches);
    }
}
