#include "support.hpp"

int main() {
    constexpr u32 h = 7, w = 11, k = 23, n = 17, r = 3, s = 2, sy = 2, sx = 3;
    constexpr u32 ih = (h - 1) * sy + r, iw = (w - 1) * sx + s;
    const auto plan = gt::solve(gt::Conv2D{h, w, k, n, r, s, sy, sx}, {{2048, 8192, 32768}});
    CHECK(plan);
    CHECK(plan.extent == gt::Tile{h, w, n, k});
    CHECK(plan.levels[0].blocked.tile.k < k);
    const auto x = test::values(ih * iw * k, 117), f = test::values(n * r * s * k, 321);
    std::vector<float> reference(h * w * n), actual(h * w * n);

    for (u32 pos = 0; pos < h * w; ++pos)
        for (u32 o = 0; o < n; ++o)
            for (u32 p = 0; p < r * s; ++p) {
                const u32 row = pos / w * sy + p / s, col = pos % w * sx + p % s;
                for (u32 c = 0; c < k; ++c)
                    reference[pos * n + o] += x[(row * iw + col) * k + c]
                                           * f[(o * r * s + p) * k + c];
            }

    gt::for_each_tile(plan, [&](gt::Block block) {
        const auto [lo, hi] = block;
        for (u32 y = lo.h; y < hi.h; ++y)
            for (u32 z = lo.w; z < hi.w; ++z)
                for (u32 o = lo.n; o < hi.n; ++o)
                    for (u32 c = lo.k; c < hi.k; ++c)
                        for (u32 i = 0; i < r; ++i)
                            for (u32 j = 0; j < s; ++j)
                                actual[(y * w + z) * n + o] +=
                                    x[((y * sy + i) * iw + z * sx + j) * k + c]
                                    * f[((o * r + i) * s + j) * k + c];
    });
    CHECK(actual == reference);
    return 0;
}
