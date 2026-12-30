#include "check.hpp"

#include <algorithm>
#include <tuple>

namespace test {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

struct Pixels {
    u64 w, h, used, wasted, lost;
};

// Small inputs keep the direct products below 64 bits. Compute a single
// scale numerator for both axes, independently of the planner's fit branch.
Pixels pixels(u64 w, u64 h, u64 cw, u64 ch, vt::Fit fit) {
    if (fit == vt::Fit::letterbox) {
        const u64 extent = (std::min)(w * ch, h * cw);
        const auto rw = (std::max)(u64{1}, (2 * extent + h) / (2 * h));
        const auto rh = (std::max)(u64{1}, (2 * extent + w) / (2 * w));
        const auto used = (std::min)(rw * rh, w * h);
        return {rw, rh, used, cw * ch - used, 0};
    }
    const u64 extent = (std::max)(w * ch, h * cw);
    const u64 rw = (extent + h - 1) / h;
    const u64 rh = (extent + w - 1) / w;
    const auto x = (rw - cw) / 2;
    const auto y = (rh - ch) / 2;
    const auto visible_w = ((x + cw) * w + rw - 1) / rw - x * w / rw;
    const auto visible_h = ((y + ch) * h + rh - 1) / rh - y * h / rh;
    const auto visible = visible_w * visible_h;
    const auto used = (std::min)(visible, cw * ch);
    return {rw, rh, used, cw * ch - used, w * h - visible};
}

struct Choice {
    u32 rows, cols;
    bool overview;
    u64 error, cost, waste;
    Pixels image;
};

bool prefer(const Choice& a, const Choice& b) {
    if (b.rows == 0) {
        return true;
    }
    return std::tuple{a.error * b.rows, vt::unlimited - a.image.used, a.image.lost,
                      a.rows * a.cols, a.rows, a.cols, !a.overview} <
           std::tuple{b.error * a.rows, vt::unlimited - b.image.used, b.image.lost,
                      b.rows * b.cols, b.rows, b.cols, !b.overview};
}

Choice exhaustive(u64 w, u64 h, const vt::Config& c) {
    const u64 side = c.tile_size / (c.patch_size * c.merge_factor);
    const auto thumb = test::pixels(w, h, c.tile_size, c.tile_size, vt::Fit::letterbox);
    Choice best{};
    for (u32 col = c.max_tiles; col > 0; --col) {
        for (u32 row = c.max_tiles; row > 0; --row) {
            const auto count = col * row;
            if (count < c.min_tiles || count > c.max_tiles) {
                continue;
            }
            const auto area = test::pixels(w, h, c.tile_size * col, c.tile_size * row, c.fit);
            const auto diff = (std::max)(col * h, row * w) - (std::min)(col * h, row * w);
            if (c.max_aspect_error &&
                diff * c.max_aspect_error->denominator > c.max_aspect_error->numerator * row * h) {
                continue;
            }
            for (const bool extra : {false, true}) {
                if ((c.thumbnail == vt::Thumbnail::none && extra) ||
                    (c.thumbnail == vt::Thumbnail::required && !extra) ||
                    (c.thumbnail == vt::Thumbnail::automatic && extra && count == 1)) {
                    continue;
                }
                const u64 cost = (count + extra) * side * side;
                const u64 waste = area.wasted + (extra ? thumb.wasted : 0);
                const Choice option{row, col, extra, diff, cost, waste, area};
                if (cost <= c.max_vision_tokens && waste <= c.max_wasted_pixels &&
                    area.lost <= c.max_cropped_pixels && test::prefer(option, best)) {
                    best = option;
                }
            }
        }
    }
    return best;
}

void compare(u32 w, u32 h, const vt::Config& config) {
    const auto expected = test::exhaustive(w, h, config);
    for (int repeat = 0; repeat < 2; ++repeat) {
        const auto p = vt::plan(w, h, config);
        if (expected.rows == 0) {
            CHECK(p.status() == vt::Status::no_feasible_grid);
            continue;
        }
        CHECK(p && p.grid().grid_rows == expected.rows && p.grid().grid_cols == expected.cols);
        CHECK(p.thumbnail().has_value() == expected.overview);
        CHECK(p.vision_tokens() == expected.cost && p.wasted_pixels() == expected.waste);
        CHECK(p.aspect_error().numerator == expected.error);
        CHECK(p.aspect_error().denominator == expected.rows * h);
        CHECK(p.grid().resized_w == expected.image.w && p.grid().resized_h == expected.image.h);
        CHECK(p.grid().effective_pixels == expected.image.used);
        CHECK(p.grid().cropped_pixels == expected.image.lost);
    }
}

} // namespace test

int main() {
    std::uint32_t state = 917;
    const auto draw = [&state](std::uint32_t range) {
        state = state * 1664525u + 1013904223u;
        return (state >> 8) % range;
    };
    for (unsigned i = 0; i < 20'000; ++i) {
        vt::Config c;
        c.tile_size = 28 * (1 + draw(16));
        c.max_tiles = 1 + draw(18);
        c.min_tiles = 1 + draw(c.max_tiles);
        c.thumbnail = static_cast<vt::Thumbnail>(draw(3));
        c.fit = static_cast<vt::Fit>(draw(2));
        c.max_vision_tokens = draw(4096);
        if (draw(2)) {
            c.max_aspect_error = vt::Fraction{draw(12), 1 + draw(11)};
        }
        if (draw(2)) {
            c.max_wasted_pixels = draw(300'000);
        }
        if (draw(2)) {
            c.max_cropped_pixels = draw(500'000);
        }
        const auto w = 1 + draw(4096);
        const auto h = 1 + draw(4096);
        test::compare(w, h, c);
    }
    return 0;
}
