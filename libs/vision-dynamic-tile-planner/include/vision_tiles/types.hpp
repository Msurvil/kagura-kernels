#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <optional>

namespace vision_tiles {

enum class Fit { letterbox, crop };
enum class Thumbnail { none, automatic, required };
enum class Status { ok, invalid_image, invalid_config, no_feasible_grid };

struct Fraction {
    std::uint64_t numerator = 0;
    std::uint64_t denominator = 1;

    [[nodiscard]] constexpr double value() const noexcept {
        return static_cast<double>(numerator) / static_cast<double>(denominator);
    }
};

inline constexpr std::uint64_t unlimited = (std::numeric_limits<std::uint64_t>::max)();
inline constexpr std::uint32_t tile_limit = 65'535;

struct Config {
    std::uint32_t tile_size = 336;
    std::uint32_t patch_size = 14;
    std::uint32_t merge_factor = 2;
    std::uint32_t min_tiles = 1;
    std::uint32_t max_tiles = 12;  // Grid only. Each overview consumes another tile's tokens.
    std::uint64_t max_vision_tokens = unlimited;
    Fit fit = Fit::letterbox;
    Thumbnail thumbnail = Thumbnail::none;
    std::optional<Fraction> max_aspect_error;
    std::uint64_t max_wasted_pixels = unlimited;  // Padding + upscaled pixels, including overview.
    std::uint64_t max_cropped_pixels = unlimited; // Source pixels excluded from the grid ROI.
};

// All rectangles are half-open. Empty content and source rectangles use all zeros.
struct Rect {
    std::uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;

    [[nodiscard]] constexpr std::uint64_t area() const noexcept {
        return std::uint64_t{x1 - x0} * (y1 - y0);
    }
    constexpr bool operator==(const Rect&) const noexcept = default;
};

struct Layout {
    std::uint32_t grid_rows = 0, grid_cols = 0;
    std::uint64_t resized_w = 0, resized_h = 0; // Before centered crop or padding.
    std::uint64_t crop_x = 0, crop_y = 0;       // Origin in the resized image.
    Rect content;                              // Visible pixels in canvas coordinates.
    Rect source_roi;                           // Visible region in original image coordinates.
    std::uint64_t effective_pixels = 0;
    std::uint64_t wasted_pixels = 0;
    std::uint64_t cropped_pixels = 0;
};

struct Tile {
    std::uint32_t row_idx = 0, col_idx = 0, tile_id = 0;
    bool is_thumbnail = false;
    Rect source_roi;
    Rect content; // Tile-local destination. Padding is also tile-local.
    std::array<Rect, 2> padding{};
    std::uint32_t padding_count = 0;
};

} // namespace vision_tiles
