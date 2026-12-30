#include "check.hpp"

#include <array>

namespace test {

using u32 = std::uint32_t;

bool overlaps(vt::Rect a, vt::Rect b) {
    return a.area() && b.area() && a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;
}

void bounds(vt::Rect rect, u32 w, u32 h) {
    CHECK(rect.x0 <= rect.x1 && rect.x1 <= w);
    CHECK(rect.y0 <= rect.y1 && rect.y1 <= h);
}

void inspect(u32 w, u32 h, const vt::Config& config) {
    const auto p = vt::plan(w, h, config);
    const bool required = config.thumbnail == vt::Thumbnail::required;
    if (config.max_vision_tokens < 144u * (config.min_tiles + required)) {
        CHECK(p.status() == vt::Status::no_feasible_grid && !p.tile(0));
        return;
    }
    CHECK(p && p.grid_tiles() >= config.min_tiles && p.grid_tiles() <= config.max_tiles);
    CHECK(p.vision_tokens() == p.tile_count() * 144);
    CHECK(p.vision_tokens() <= config.max_vision_tokens);
    CHECK(!required || p.thumbnail());
    CHECK(!p.tile(p.tile_count()));
    std::uint64_t content = 0;
    for (u32 i = 0; i < p.tile_count(); ++i) {
        const auto tile = p.tile(i);
        CHECK(tile && tile->tile_id == i);
        CHECK(tile->is_thumbnail == (i == p.grid_tiles()));
        if (!tile->is_thumbnail) {
            CHECK(tile->row_idx == i / p.grid().grid_cols);
            CHECK(tile->col_idx == i % p.grid().grid_cols);
            content += tile->content.area();
        } else {
            CHECK(tile->source_roi == vt::Rect{0, 0, w, h});
        }
        test::bounds(tile->source_roi, w, h);
        test::bounds(tile->content, config.tile_size, config.tile_size);
        CHECK((tile->source_roi.area() == 0) == (tile->content.area() == 0));
        CHECK(tile->padding_count <= tile->padding.size());
        auto sum = tile->content.area();
        for (u32 j = 0; j < tile->padding_count; ++j) {
            const auto pad = tile->padding[j];
            test::bounds(pad, config.tile_size, config.tile_size);
            CHECK(pad.area() > 0 && !test::overlaps(pad, tile->content));
            if (j == 1) {
                CHECK(!test::overlaps(pad, tile->padding[0]));
            }
            sum += pad.area();
        }
        CHECK(sum == config.tile_size * config.tile_size);
    }
    CHECK(content == p.grid().content.area());
    CHECK(p.grid().source_roi.area() + p.grid().cropped_pixels == std::uint64_t{w} * h);
}

} // namespace test

int main() {
    struct Image { std::uint32_t w, h, rows, cols; };
    constexpr std::array images{
        Image{4000, 100, 1, 12}, Image{100, 4000, 12, 1},
        Image{16, 16, 1, 1}, Image{7680, 4320, 2, 4}
    };
    for (const auto image : images) {
        vt::Config c;
        const auto base = vt::plan(image.w, image.h, c);
        CHECK(base.grid().grid_rows == image.rows && base.grid().grid_cols == image.cols);
        for (const auto fit : {vt::Fit::letterbox, vt::Fit::crop}) {
            c.fit = fit;
            for (const auto mode : {vt::Thumbnail::none, vt::Thumbnail::automatic,
                                    vt::Thumbnail::required}) {
                c.thumbnail = mode;
                for (const auto lower : {1u, 3u, 7u, 12u}) {
                    c.min_tiles = lower;
                    for (unsigned budget = 0; budget <= 14 * 144; budget += 17) {
                        c.max_vision_tokens = budget;
                        test::inspect(image.w, image.h, c);
                    }
                }
            }
        }
    }
    return 0;
}
