#include "support.hpp"

#include <limits>

int main() {
    constexpr u32 last = (std::numeric_limits<u32>::max)();
    constexpr u64 capacity = (std::numeric_limits<u64>::max)();
    constexpr auto overflow = gt::Status::overflow;
    CHECK(gt::solve(gt::Matmul{last, last, last}).status == overflow);
    CHECK(gt::solve(gt::Conv2D{1, 1, 1, 1, last, last}).status == overflow);
    CHECK(gt::solve(gt::Conv2D{2, 2, 1, 1, 1, 1, last, last}).status == overflow);
    CHECK(gt::solve(gt::Matmul{last, 1, last}).status == overflow);

    constexpr u64 budget = (u64{1} << 32) + 1;
    constexpr gt::CacheHierarchy cache{{budget, capacity, capacity}, 1, 100};
    for (auto op : {gt::Matmul{last, 1, 1, 1}, gt::Matmul{1, 1, last, 1}}) {
        const auto plan = gt::solve(op, cache);
        CHECK(plan);
        CHECK(plan.levels[0].blocked.footprint_bytes == budget);
        CHECK(plan.levels[1].blocked.footprint_bytes == u64{2} * last + 1);
        CHECK(plan.levels[2].budget_bytes == capacity);
        u32 blocks = 0;
        u64 count = 0;
        gt::for_each_tile(plan, [&](gt::Block block) {
            const auto [a, b] = block;
            count += u64{b.w - a.w} * (b.k - a.k);
            CHECK(++blocks <= 2);
        });
        CHECK(blocks == 2 && count == last);
    }

    const auto wide = gt::solve(gt::Matmul{1, last, 1, 1},
                                {{capacity, capacity, capacity}, 1u << 31, 100});
    CHECK(wide);
    CHECK(wide.levels[0].blocked.line_fills == u64{last} + 3);
    return 0;
}
