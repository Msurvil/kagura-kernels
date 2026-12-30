#include "check.hpp"

int main() {
    vt::Config c;
    c.max_vision_tokens = 143;
    CHECK(vt::plan(600, 600, c).status() == vt::Status::no_feasible_grid);
    c.max_vision_tokens = 144;
    const auto one = vt::plan(600, 600, c);
    CHECK(one.tokens_per_tile() == 144 && one.vision_tokens() == 144);

    c.tile_size = 448;
    c.thumbnail = vt::Thumbnail::automatic;
    c.max_vision_tokens = 3 * 256 - 1;
    const auto tight = vt::plan(4000, 2000, c);
    CHECK(tight.grid_tiles() == 2 && !tight.thumbnail());
    CHECK(tight.vision_tokens() == 512);
    ++c.max_vision_tokens;
    const auto with = vt::plan(4000, 2000, c);
    CHECK(with.grid_tiles() == 2 && with.tile_count() == 3 && with.thumbnail());
    CHECK(with.vision_tokens() == 768);
    CHECK(!vt::plan(4000, 4000, c).thumbnail());

    c.thumbnail = vt::Thumbnail::required;
    --c.max_vision_tokens;
    const auto reserved = vt::plan(4000, 2000, c);
    CHECK(reserved.grid_tiles() == 1 && reserved.thumbnail());
    CHECK(reserved.vision_tokens() == 512);
    c.min_tiles = 2;
    CHECK(!vt::plan(4000, 2000, c));
    c.max_tiles = 2;
    ++c.max_vision_tokens;
    CHECK(vt::plan(4000, 2000, c).tile_count() == 3);

    c.tile_size = 384;
    c.patch_size = 16;
    CHECK(vt::plan(1, 1, c).tokens_per_tile() == 144);
    c.merge_factor = 3;
    CHECK(vt::plan(1, 1, c).vision_tokens() == 3 * 64);
    c.merge_factor = 1;
    c.max_vision_tokens = 3 * 576;
    CHECK(vt::plan(1, 1, c).vision_tokens() == c.max_vision_tokens);
    return 0;
}
