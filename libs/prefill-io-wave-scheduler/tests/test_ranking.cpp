#include "support.hpp"

#include <array>
#include <limits>

int main() {
    using namespace prefill_io;
    constexpr auto max_bytes = std::numeric_limits<std::uint64_t>::max();
    constexpr auto max_tokens = std::numeric_limits<std::uint32_t>::max();
    WaveScheduler plan(10);
    const std::array<Expert, 8> mixed{{
        {1, 4}, {2, 1}, {12, 6}, {3, 2}, {0, 1}, {7, 3}, {5, 20}, {2, 2}
    }};
    CHECK(plan.plan(mixed, {20, 3}) == Status::Ok);
    CHECK(test::equal_ids(plan.cold_order(), {5, 1, 2, 3, 7, 0, 6}));

    // These adjacent byte counts collapse to the same double. The last pair
    // is an exact tie with products too large for a 64-bit integer.
    const std::array<Expert, 6> wide{{
        {max_tokens, max_bytes}, {max_tokens, max_bytes - 1},
        {max_tokens, max_bytes - 2}, {max_tokens, max_tokens},
        {max_tokens / 64, (std::uint64_t{1} << 36) * (max_tokens / 64)},
        {max_tokens / 32, (std::uint64_t{1} << 36) * (max_tokens / 32)}
    }};
    CHECK(plan.plan(wide, {max_bytes, 10}) == Status::Ok);
    CHECK(test::equal_ids(plan.cold_order(), {3, 2, 1, 0, 4, 5}));
    CHECK(plan.plan(mixed, {max_bytes, 1}) == Status::Ok);
    CHECK(test::equal_ids(plan.cold_order(), {5, 1, 2, 3, 7, 0, 6}));
}
