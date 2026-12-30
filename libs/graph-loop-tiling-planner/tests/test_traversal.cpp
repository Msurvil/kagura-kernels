#include "support.hpp"

int main() {
    const auto plan = gt::solve(gt::Conv2D{7, 13, 37, 19, 2, 2}, {{640, 5120, 24576}, 32, 100});
    CHECK(plan);
    const auto shape = plan.extent;
    for (std::size_t level = 0; level < 3; ++level) {
        const auto step = plan.levels[level].blocked.tile;
        std::vector<u32> next(shape.h * shape.w * shape.n);
        gt::for_each_tile(plan, [&](gt::Block block) {
            const auto [lo, hi] = block;
            for (auto axis : {&gt::Tile::h, &gt::Tile::w, &gt::Tile::n, &gt::Tile::k}) {
                CHECK(lo.*axis % (step.*axis) == 0);
                CHECK(hi.*axis == (std::min)(shape.*axis, lo.*axis + step.*axis));
            }
            for (u32 y = lo.h; y < hi.h; ++y)
                for (u32 x = lo.w; x < hi.w; ++x)
                    for (u32 n = lo.n; n < hi.n; ++n) {
                        auto& cursor = next[(y * shape.w + x) * shape.n + n];
                        CHECK(cursor == lo.k);
                        cursor = hi.k;
                    }
        }, level);
        for (auto cursor : next) CHECK(cursor == shape.k);
    }

    const auto unexpected = [](gt::Block) { CHECK(false); };
    gt::for_each_tile(gt::Plan{}, unexpected);
    gt::for_each_tile(plan, unexpected, 3);
    auto broken = plan;
    broken.levels[1].blocked.tile.w = 0;
    gt::for_each_tile(broken, unexpected);
    return 0;
}
