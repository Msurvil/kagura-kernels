#include "check.hpp"

namespace test {

void invalid(vt::Config c) {
    const auto p = vt::plan(1, 1, c);
    CHECK(p.status() == vt::Status::invalid_config);
    CHECK(!p && p.tile_count() == 0 && p.vision_tokens() == 0 && !p.tile(0));
}

} // namespace test

int main() {
    constexpr auto max = (std::numeric_limits<std::uint32_t>::max)();
    CHECK(vt::plan(0, 0).status() == vt::Status::invalid_image);
    CHECK(!vt::plan(0, max) && !vt::plan(max, 0));
    test::invalid({.tile_size = 0});
    test::invalid({.tile_size = 65'536, .patch_size = 16});
    test::invalid({.patch_size = 0});
    test::invalid({.patch_size = 13});
    test::invalid({.patch_size = 16}); // 21 patches cannot be merged in pairs.
    test::invalid({.merge_factor = 0});
    test::invalid({.merge_factor = max});
    test::invalid({.min_tiles = 0});
    test::invalid({.min_tiles = 13});
    test::invalid({.max_tiles = 65'536});
    test::invalid({.fit = static_cast<vt::Fit>(99)});
    test::invalid({.thumbnail = static_cast<vt::Thumbnail>(99)});
    test::invalid({.max_aspect_error = vt::Fraction{1, 0}});

    vt::Config c;
    c.max_tiles = 1;
    c.max_aspect_error = vt::Fraction{vt::unlimited - 1, vt::unlimited};
    CHECK(!vt::plan(max - 1, (max - 1) / 2, c)); // Error exactly 1.
    CHECK(vt::plan(1, max, c));
    c.max_aspect_error = vt::Fraction{1, max};
    CHECK(vt::plan(max - 1, max, c));
    CHECK(!vt::plan(max, max - 1, c));
    c.max_aspect_error.reset();
    const auto tiny_axis = vt::plan(max, 1, c);
    CHECK(tiny_axis.grid().resized_h == 1);
    CHECK(tiny_axis.tile(0)->source_roi == vt::Rect{0, 0, max, 1});
    const auto square = vt::plan(max, max, c);
    CHECK(square.grid().source_roi.area() == std::uint64_t{max} * max);
    CHECK(!square.tile(max));

    c.tile_size = c.min_tiles = c.max_tiles = vt::tile_limit;
    c.patch_size = c.merge_factor = 1;
    c.thumbnail = vt::Thumbnail::required;
    c.fit = vt::Fit::crop;
    const auto wide = vt::plan(max, 1, c);
    CHECK(wide && wide.grid().grid_cols == vt::tile_limit);
    CHECK(wide.vision_tokens() == 65'536ull * 65'535 * 65'535);
    CHECK(wide.grid().resized_w == std::uint64_t{max} * c.tile_size);
    const auto left = (max - vt::tile_limit) / 2;
    CHECK(wide.grid().source_roi == vt::Rect{left, 0, max - left, 1});
    CHECK(wide.tile(0)->source_roi == vt::Rect{left, 0, left + 1, 1});
    CHECK(wide.tile(65'534)->source_roi == vt::Rect{max - left - 1, 0, max - left, 1});
    CHECK(wide.tile(65'535)->source_roi == vt::Rect{0, 0, max, 1});
    CHECK(!wide.tile(65'536));
    const auto tall = vt::plan(1, max, c);
    CHECK(tall.grid().grid_rows == vt::tile_limit);
    CHECK(tall.tile(32'767)->source_roi == vt::Rect{0, max / 2, 1, max / 2 + 1});
    c.max_vision_tokens = wide.vision_tokens() - 1;
    CHECK(!vt::plan(max, 1, c));
    return 0;
}
