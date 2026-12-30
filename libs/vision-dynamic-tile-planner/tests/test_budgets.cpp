#include "check.hpp"

int main() {
    vt::Config c;
    c.max_tiles = 1;
    c.max_aspect_error = vt::Fraction{1, 3};
    CHECK(vt::plan(400, 300, c));
    CHECK(!vt::plan(401, 300, c));
    c.max_aspect_error = vt::Fraction{0, 1};
    CHECK(!vt::plan(400, 300, c));
    c.max_tiles = 12;
    CHECK(vt::plan(400, 300, c).grid_tiles() == 12);

    c.max_aspect_error.reset();
    c.max_tiles = 1;
    c.max_wasted_pixels = 336 * 168;
    const auto padded = vt::plan(1200, 600, c);
    CHECK(padded && padded.wasted_pixels() == c.max_wasted_pixels);
    --c.max_wasted_pixels;
    CHECK(!vt::plan(1200, 600, c));
    c.max_wasted_pixels = 336 * 336 - 256;
    CHECK(vt::plan(16, 16, c));
    --c.max_wasted_pixels;
    CHECK(!vt::plan(16, 16, c));

    // A larger exact grid would need upscaling. The smaller one fits.
    c.max_tiles = 12;
    c.max_wasted_pixels = 0;
    CHECK(vt::plan(800, 800, c).grid_tiles() == 4);
    c.thumbnail = vt::Thumbnail::automatic;
    const auto skipped = vt::plan(672, 336, c);
    CHECK(skipped && !skipped.thumbnail() && skipped.grid_tiles() == 2);
    c.thumbnail = vt::Thumbnail::required;
    CHECK(!vt::plan(672, 336, c));
    c.max_wasted_pixels = 336 * 168;
    const auto required = vt::plan(672, 336, c);
    CHECK(required && required.wasted_pixels() == c.max_wasted_pixels);

    c.thumbnail = vt::Thumbnail::none;
    c.fit = vt::Fit::crop;
    c.max_tiles = 1;
    c.max_cropped_pixels = 600 * 600;
    const auto clipped = vt::plan(1200, 600, c);
    CHECK(clipped && clipped.grid().cropped_pixels == c.max_cropped_pixels);
    CHECK(clipped.wasted_pixels() == 0);
    --c.max_cropped_pixels;
    CHECK(!vt::plan(1200, 600, c));
    c.max_tiles = 2;
    CHECK(vt::plan(1200, 600, c).grid().cropped_pixels == 0);
    return 0;
}
