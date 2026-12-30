#include "check.hpp"

int main() {
    vt::Config c;
    c.tile_size = 8;
    c.patch_size = 2;
    c.min_tiles = c.max_tiles = 2;
    const auto wide = vt::plan(11, 3, c);
    CHECK(wide.grid().resized_w == 16 && wide.grid().resized_h == 4);
    CHECK(wide.grid().content == vt::Rect{0, 2, 16, 6});
    const auto first = wide.tile(0);
    const auto second = wide.tile(1);
    CHECK(first && second && !wide.tile(2));
    CHECK(first->content == vt::Rect{0, 2, 8, 6});
    CHECK(first->source_roi == vt::Rect{0, 0, 6, 3});
    CHECK(second->source_roi == vt::Rect{5, 0, 11, 3});
    CHECK(second->padding_count == 2);
    CHECK(second->padding[0] == vt::Rect{0, 0, 8, 2});
    CHECK(second->padding[1] == vt::Rect{0, 6, 8, 8});
    CHECK(second->row_idx == 0 && second->col_idx == 1 && second->tile_id == 1);

    c.min_tiles = c.max_tiles = 1;
    const auto tall = vt::plan(3, 5, c);
    CHECK(tall.grid().resized_w == 5 && tall.grid().resized_h == 8);
    CHECK(tall.tile(0)->content == vt::Rect{1, 0, 6, 8});
    CHECK(tall.tile(0)->padding[0] == vt::Rect{0, 0, 1, 8});
    CHECK(tall.tile(0)->padding[1] == vt::Rect{6, 0, 8, 8});
    CHECK(vt::plan(16, 5, c).grid().resized_h == 3); // Half rounds up.

    c.min_tiles = c.max_tiles = 5;
    const auto forced = vt::plan(3, 2, c);
    CHECK(forced.grid().grid_rows == 5);
    CHECK(forced.tile(0)->content == vt::Rect{});
    CHECK(forced.tile(0)->source_roi == vt::Rect{});
    CHECK(forced.tile(0)->padding_count == 1);
    CHECK(forced.tile(0)->padding[0] == vt::Rect{0, 0, 8, 8});
    CHECK(forced.tile(2)->source_roi == vt::Rect{0, 0, 3, 2});
    CHECK(forced.tile(2)->content == vt::Rect{0, 1, 8, 6});

    c.fit = vt::Fit::crop;
    c.min_tiles = c.max_tiles = 2;
    c.thumbnail = vt::Thumbnail::required;
    const auto crop = vt::plan(11, 3, c);
    CHECK(crop.grid().resized_w == 30 && crop.grid().resized_h == 8);
    CHECK(crop.grid().crop_x == 7 && crop.grid().crop_y == 0);
    CHECK(crop.grid().source_roi == vt::Rect{2, 0, 9, 3});
    CHECK(crop.tile(0)->source_roi == vt::Rect{2, 0, 6, 3});
    CHECK(crop.tile(1)->source_roi == vt::Rect{5, 0, 9, 3});
    CHECK(crop.tile(1)->padding_count == 0);
    CHECK(crop.tile(1)->content == vt::Rect{0, 0, 8, 8});
    const auto thumb = crop.tile(2);
    CHECK(thumb && thumb->is_thumbnail && thumb->tile_id == 2);
    CHECK(thumb->row_idx == 0 && thumb->col_idx == 0);
    CHECK(thumb->source_roi == vt::Rect{0, 0, 11, 3});
    CHECK(thumb->content == vt::Rect{0, 3, 8, 5});
    CHECK(thumb->padding_count == 2);

    c.min_tiles = c.max_tiles = 1;
    const auto odd = vt::plan(3, 7, c);
    CHECK(odd.grid().resized_h == 19 && odd.grid().crop_y == 5);
    CHECK(odd.tile(0)->source_roi == vt::Rect{0, 1, 3, 5});
    return 0;
}
