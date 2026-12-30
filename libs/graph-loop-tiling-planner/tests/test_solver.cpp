#include "support.hpp"

#include <algorithm>
#include <limits>

namespace test {
// Unit stride, one element per line. Enumerate all legal nestings at
// each stage and sum each edge block independently.
u64 brute_force(gt::Conv2D op, gt::Tile child, u64 budget) {
    const auto [h, w, k, n, r, s, sy, sx, element] = op;
    const auto legal = [](u32 size, u32 step, u32 full) {
        return size == full || size % step == 0;
    };
    const auto lines = [=](u32 y, u32 x, u32 c, u32 z) {
        return ((y + r - 1) * (x + s - 1) + c * r * s) * z + y * x * c;
    };
    u64 best = (std::numeric_limits<u64>::max)();
    for (u32 a = 1; a <= h; ++a)
        for (u32 b = 1; b <= w; ++b)
            for (u32 d = 1; d <= n; ++d)
                for (u32 f = 1; f <= k; ++f) {
                    if (!legal(a, child.h, h) || !legal(b, child.w, w)
                        || !legal(d, child.n, n) || !legal(f, child.k, k)
                        || lines(a, b, d, f) * element > budget) continue;
                    u64 total = 0;
                    for (u32 y = 0; y < h; y += a)
                        for (u32 x = 0; x < w; x += b)
                            for (u32 o = 0; o < n; o += d)
                                for (u32 c = 0; c < k; c += f)
                                    total += lines((std::min)(a, h - y), (std::min)(b, w - x),
                                                   (std::min)(d, n - o), (std::min)(f, k - c));
                    best = (std::min)(best, total);
                }
    return best;
}
} // namespace test

int main() {
    for (auto op : {gt::Conv2D{1, 9, 11, 7, 1, 1}, gt::Conv2D{4, 5, 7, 6, 3, 2}}) {
        for (u64 bytes : {52u, 96u, 156u, 280u, 548u}) {
            auto plan = gt::solve(op, {{bytes, 3 * bytes, 9 * bytes}, 4, 100});
            CHECK(plan);
            gt::Tile child{1, 1, 1, 1};
            for (auto level : plan.levels) {
                CHECK(level.blocked.line_fills == test::brute_force(op, child, level.budget_bytes));
                child = level.blocked.tile;
            }
        }
    }
    // A 30-channel run fits exactly, between the sampled sizes 16 and 32.
    const auto narrow = gt::solve(gt::Matmul{1, 1000, 1}, {{244, 244, 244}, 4, 100});
    CHECK(narrow);
    for (auto level : narrow.levels) {
        CHECK(level.sequential.line_fills == 2034);
        CHECK(level.blocked.line_fills <= level.sequential.line_fills);
    }
    return 0;
}
