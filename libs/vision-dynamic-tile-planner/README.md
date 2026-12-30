# vision-dynamic-tile-planner

A standalone MIT-licensed C++20 library for planning image tiles before vision
encoding. It needs only the standard library. Planning and indexed tile lookup
allocate no heap memory and read no image data.

## Use

Link the CMake target `vision_tiles::vision_tiles` after adding the project with
`add_subdirectory`. The example produces a 2-row, 4-column grid and one overview,
using 1,296 tokens.

```cpp
#include <vision_tiles/planner.hpp>
#include <iostream>

int main() {
    vision_tiles::Config config;
    config.max_vision_tokens = 1728;
    config.thumbnail = vision_tiles::Thumbnail::automatic;
    config.max_aspect_error = vision_tiles::Fraction{1, 4};
    const auto plan = vision_tiles::plan(7680, 4320, config);
    if (!plan) {
        return 1;
    }

    std::cout << plan.vision_tokens() << '\n';
    for (std::uint32_t i = 0; i < plan.tile_count(); ++i) {
        const auto tile = *plan.tile(i);
        std::cout << tile.tile_id << ' ' << tile.row_idx << ' ' << tile.col_idx
                  << ' ' << tile.is_thumbnail << '\n';
    }
    return 0;
}
```

## Selection and budgets

Image dimensions accept every positive 32-bit unsigned value. The default tile
side `T` is 336, patch side `P` is 14 and merge side `M` is 2. These must be
positive, with `T` divisible by `P` and `T/P` divisible by `M`. Both `T` and the
grid limit are capped at 65,535 to keep canvas coordinates and score products
representable. The default grid range is 1–12 tiles.

For each row count `r`, the planner checks every column count `c` satisfying
`min_tiles <= r*c <= max_tiles` and the token budget. Each tile costs
`(T/P/M)^2` tokens, including any overview. No special tokens are assumed.

The following inclusive limits are optional.

| Config field | Quantity |
| --- | --- |
| `max_vision_tokens` | Tokens for the entire plan |
| `max_aspect_error` | Exact fraction bounding `abs(c*H - r*W)/(r*H)` |
| `max_wasted_pixels` | Output pixels spent on padding or upscaling, including the overview |
| `max_cropped_pixels` | Original pixels outside the grid's visible source ROI |

Each layout retains `min(content.area(), source_roi.area())` effective pixels.
Waste equals canvas area minus that count. The winning grid minimizes exact
aspect error, then maximizes effective pixels, minimizes cropped pixels, and
minimizes token cost. With equal detail, lower cost also means less waste.
Remaining ties prefer fewer rows, then fewer columns. Selection uses integer
arithmetic. `aspect_error().value()` converts the result to double for reporting.

`Thumbnail::none` is the default. `automatic` appends a letterboxed overview
to a multi-tile winner if the remaining token and waste budgets allow it.
`required` reserves both budgets before selection, even for a one-tile grid.
The overview is separate from the grid tile limits.

Check `plan.status()` for `invalid_image`, `invalid_config` (including a zero
fraction denominator), or `no_feasible_grid`. A failed plan has zero tiles.
`tile(i)` returns an empty optional for any out-of-range index.

## Geometry

- `Fit::letterbox` fits the image inside the canvas. The free dimension rounds
  to the nearest pixel, halves up, with a minimum of one. `Fit::crop` covers
  the canvas and rounds the free dimension up. Both center the result, with
  the extra pixel of odd padding or clipping on the right or bottom.
- `resized_w` and `resized_h` describe the image before padding or clipping.
  `crop_x` and `crop_y` locate the crop in that image. Layout content uses
  canvas coordinates. Tile content and padding use tile-local coordinates.
- Rectangles are half-open. Source ROIs use original-image coordinates and
  round outward, so adjacent ROIs can share a pixel. Preserve the global
  resize transform when sampling across seams. A fully padded tile has empty
  source and content rectangles. Read only `padding_count` padding entries.
- IDs are zero-based in row-major order. The overview has the final ID,
  position `(0, 0)` in its own layout, and `is_thumbnail == true`.

## Build and verify

The following commands use the workspace build wrapper. On a standalone
system, omit `oss-build-slot`. The sanitizer option supports GCC and Clang.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DVDTP_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
./build-rel/tile_planner_bench
```

Nine CTests exercise scoring, tokens, pixel budgets, geometry, source projection,
extreme inputs, parity against 20,000 exhaustive reference cases, heap
allocations and integer boundaries.

## Benchmark

The benchmark generates 131,072 distinct width and height pairs in the range
16–8,207 before timing. It uses the default grid and letterbox settings with
automatic thumbnails and a 1,728-token budget. One warm-up precedes nine timed
passes. Timing includes planning and summary accumulation and excludes tile
lookup. Mean distortion is the absolute difference in width-to-height ratios.

Measured on Linux x86-64 in a GCC 13.3 Release build, the median was
**196.70 ns/plan** (5,083,988 plans/s). Mean absolute aspect distortion was
**1.211201998** and the checksum was `115753939161`. This mean includes wide
panoramas whose aspect ratios exceed the maximum grid ratio of 12.
