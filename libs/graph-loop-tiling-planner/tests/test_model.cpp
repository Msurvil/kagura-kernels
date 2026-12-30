#include "support.hpp"

#include <algorithm>

namespace test {
// Count distinct padded addresses directly, including on clipped edges.
void measure(gt::Conv2D op, const gt::Plan& plan, std::size_t level,
             gt::Estimate expected, u32 line) {
    const auto [h, w, k, n, r, s, sy, sx, element] = op;
    const u32 lanes = line / element;
    const u32 iw = (w - 1) * sx + s;
    const u32 kl = (k + lanes - 1) / lanes, nl = (n + lanes - 1) / lanes;
    const u32 filter = ((h - 1) * sy + r) * iw * kl;
    const u32 out = filter + n * r * s * kl;
    u64 fills = 0, peak = 0;
    gt::for_each_tile(plan, [&](gt::Block block) {
        const auto [a, b] = block;
        std::vector<unsigned char> seen(out + h * w * nl);
        for (u32 y = a.h; y < b.h; ++y)
            for (u32 x = a.w; x < b.w; ++x)
                for (u32 o = a.n; o < b.n; ++o) {
                    seen[out + (y * w + x) * nl + o / lanes] = 1;
                    for (u32 i = 0; i < r; ++i)
                        for (u32 j = 0; j < s; ++j)
                            for (u32 c = a.k; c < b.k; ++c) {
                                seen[((y * sy + i) * iw + x * sx + j) * kl + c / lanes] = 1;
                                seen[filter + ((o * r + i) * s + j) * kl + c / lanes] = 1;
                            }
                }
        const auto lines = static_cast<u64>(std::count(seen.begin(), seen.end(), 1));
        peak = (std::max)(peak, lines);
        fills += lines;
    }, level);
    CHECK(fills == expected.line_fills);
    CHECK(peak * line == expected.footprint_bytes);
}
} // namespace test

int main() {
    for (auto op : {gt::Conv2D{4, 7, 17, 13, 3, 2, 2, 1},
                    gt::Conv2D{5, 4, 11, 9, 2, 2, 3, 4, 2},
                    gt::Conv2D{1, 9, 23, 19, 1, 1, 1, 1, 8}}) {
        for (u32 line : {16u, 64u}) {
            const gt::CacheHierarchy cache{{1024, 3000, 15360}, line, 100};
            const auto plan = gt::solve(op, cache);
            CHECK(plan);
            for (std::size_t i = 0; i < 3; ++i) {
                const auto& entry = plan.levels[i];
                test::measure(op, plan, i, entry.blocked, line);
                auto linear = plan;
                linear.levels[2].blocked = entry.sequential;
                test::measure(op, linear, 2, entry.sequential, line);
            }
        }
    }
    return 0;
}
