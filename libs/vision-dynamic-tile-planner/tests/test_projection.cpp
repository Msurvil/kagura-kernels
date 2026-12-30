#include "check.hpp"

namespace test {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

// Project each original pixel forward as an interval. A tile includes it
// exactly when the two half-open intervals have positive overlap.
struct Interval {
    u32 start = 0, end = 0;
};

Interval visible(u32 original, u64 scaled, u32 padding, u64 crop, u32 offset, u32 side) {
    const auto tile_start = (offset + crop) * original;
    const auto tile_end = tile_start + side * original;
    Interval result;
    for (u32 pixel = 0; pixel < original; ++pixel) {
        const auto edge = pixel * scaled + padding * original;
        if (edge < tile_end && tile_start < edge + scaled) {
            if (result.end == 0) {
                result.start = pixel;
            }
            result.end = pixel + 1;
        }
    }
    return result;
}

void project(u32 w, u32 h, const vt::Config& c) {
    const auto p = vt::plan(w, h, c);
    CHECK(p);
    for (u32 i = 0; i < p.tile_count(); ++i) {
        const auto tile = p.tile(i);
        CHECK(tile);
        const auto& layout = tile->is_thumbnail ? *p.thumbnail() : p.grid();
        const auto x = test::visible(w, layout.resized_w, layout.content.x0, layout.crop_x,
                                     tile->col_idx * c.tile_size, c.tile_size);
        const auto y = test::visible(h, layout.resized_h, layout.content.y0, layout.crop_y,
                                     tile->row_idx * c.tile_size, c.tile_size);
        if (x.end == 0 || y.end == 0) {
            CHECK(tile->source_roi == vt::Rect{});
        } else {
            CHECK(tile->source_roi == vt::Rect{x.start, y.start, x.end, y.end});
        }
    }
}

} // namespace test

int main() {
    vt::Config config;
    config.tile_size = 8;
    config.patch_size = 2;
    config.thumbnail = vt::Thumbnail::automatic;
    for (unsigned w = 1; w <= 47; ++w) {
        for (unsigned h = 1; h <= 47; ++h) {
            config.min_tiles = config.max_tiles = 1 + (w * 13 + h) % 16;
            config.fit = vt::Fit::letterbox;
            test::project(w, h, config);
            config.fit = vt::Fit::crop;
            test::project(w, h, config);
        }
    }

    // The inverse mapping here would overflow a direct 64-bit cross product.
    vt::Config wide;
    wide.fit = vt::Fit::crop;
    wide.min_tiles = wide.max_tiles = 4;
    const auto p = vt::plan(4'294'967'291u, 11, wide);
    CHECK(p.grid().resized_w == 131'191'728'162ull && p.grid().crop_x == 65'595'863'409ull);
    for (unsigned i = 0; i < 4; ++i) {
        const auto start = 2'147'483'623u + 11 * i;
        CHECK(p.tile(i)->source_roi == vt::Rect{start, 0, start + 12, 11});
    }
    return 0;
}
