#include "check.hpp"

int main() {
    vt::Config config;
    const auto icon = vt::plan(16, 16, config);
    CHECK(icon && icon.grid_tiles() == 1);
    CHECK(icon.grid().effective_pixels == 256);
    CHECK(icon.wasted_pixels() == 336 * 336 - 256);

    const auto large = vt::plan(4096, 4096, config);
    CHECK(large && large.grid().grid_rows == 3 && large.grid().grid_cols == 3);
    CHECK(large.grid().effective_pixels == 1008 * 1008);
    CHECK(large.wasted_pixels() == 0);
    CHECK(large.aspect_error().numerator == 0);

    // Saturated source detail favors the cheaper of two exact matches.
    const auto exact = vt::plan(672, 336, config);
    CHECK(exact.grid_tiles() == 2);
    const auto more = vt::plan(673, 337, config);
    CHECK(more.grid().grid_rows == 2 && more.grid().grid_cols == 4);

    config.min_tiles = 5;
    config.max_tiles = 5;
    const auto prime = vt::plan(800, 600, config);
    CHECK(prime.grid().grid_rows == 5 && prime.grid().grid_cols == 1);
    CHECK(prime.aspect_error().numerator == 3400);
    CHECK(prime.aspect_error().denominator == 3000);

    config.min_tiles = 1;
    config.max_tiles = 2;
    // Both 1:1 and 2:1 have absolute error 1/2. Larger visible area wins.
    const auto detail = vt::plan(3000, 2000, config);
    CHECK(detail.grid_tiles() == 2 && detail.grid().grid_cols == 2);
    const auto cheap = vt::plan(30, 20, config);
    CHECK(cheap.grid_tiles() == 1);

    // Equal aspect error, area, and token cost resolve by ascending row.
    config.min_tiles = 2;
    const auto tied = vt::plan(5, 4, config);
    CHECK(tied.grid().grid_rows == 1 && tied.grid().grid_cols == 2);
    CHECK(tied.aspect_error().value() == 0.75);
    return 0;
}
