#include "support.hpp"

#include <limits>

int main() {
    std::mt19937 rng(1771);
    const auto draw = [&](u32 bound) { return 1u + static_cast<u32>(rng() % bound); };
    for (int i = 0; i < 256; ++i) {
        const gt::Conv2D op{draw(62), draw(59), draw(143), draw(123),
                            draw(4), draw(4), draw(4), draw(4), 1u << (draw(4) - 1)};
        const gt::CacheHierarchy cache{{8192, 54000, 204800}, 8u << draw(4), 64 + draw(36)};
        const auto plan = gt::solve(op, cache);
        CHECK(plan);
        CHECK(plan == gt::solve(op, cache));

        const u32 lanes = cache.line_bytes / op.element_bytes;
        gt::Tile prev{1, 1, 1, (std::min)(op.in_channels, lanes)};
        u64 cost = (std::numeric_limits<u64>::max)();
        for (std::size_t j = 0; j < 3; ++j) {
            const auto& level = plan.levels[j];
            CHECK(level.budget_bytes == cache.bytes[j] * cache.usable_percent / 100
                                            / cache.line_bytes * cache.line_bytes);
            for (auto e : {level.blocked, level.sequential}) {
                CHECK(e.footprint_bytes <= level.budget_bytes);
                CHECK(e.footprint_bytes % cache.line_bytes == 0);
                CHECK(e.line_fills >= e.footprint_bytes / cache.line_bytes);
                CHECK(e.tile.k == op.in_channels || e.tile.k % lanes == 0);
                CHECK(e.tile.n == op.out_channels || e.tile.n % lanes == 0 || lanes % e.tile.n == 0);
            }
            const auto tile = level.blocked.tile;
            for (auto axis : {&gt::Tile::h, &gt::Tile::w, &gt::Tile::n, &gt::Tile::k}) {
                CHECK(tile.*axis >= prev.*axis && tile.*axis <= plan.extent.*axis);
                CHECK(tile.*axis == plan.extent.*axis || tile.*axis % (prev.*axis) == 0);
            }
            CHECK(level.blocked.line_fills <= cost);
            if (j == 0) CHECK(level.blocked.line_fills <= level.sequential.line_fills);
            cost = level.blocked.line_fills;
            prev = tile;
        }

        const gt::Matmul mm{op.width, op.out_channels, op.in_channels, op.element_bytes};
        const gt::Conv2D point{1, mm.m, mm.k, mm.n, 1, 1, 1, 1, mm.element_bytes};
        CHECK(gt::solve(mm, cache) == gt::solve(point, cache));
    }
    return 0;
}
