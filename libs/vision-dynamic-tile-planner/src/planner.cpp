#include "vision_tiles/planner.hpp"
#include "detail.hpp"

#include <algorithm>

namespace vision_tiles {
namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

bool valid(const Config& c) noexcept {
    return c.tile_size > 0 && c.tile_size <= tile_limit &&
           c.patch_size > 0 && c.tile_size % c.patch_size == 0 &&
           c.merge_factor > 0 && (c.tile_size / c.patch_size) % c.merge_factor == 0 &&
           c.min_tiles > 0 && c.min_tiles <= c.max_tiles && c.max_tiles <= tile_limit &&
           (!c.max_aspect_error || c.max_aspect_error->denominator != 0) &&
           (c.fit == Fit::letterbox || c.fit == Fit::crop) &&
           (c.thumbnail == Thumbnail::none || c.thumbnail == Thumbnail::automatic ||
            c.thumbnail == Thumbnail::required);
}

// Aspect ties use absolute retained detail, then loss and the cheapest canvas.
// With equal detail, minimizing tokens also minimizes wasted output pixels:
// wasted = tile_count * tile_size^2 - effective. Exact ties keep row-major order.
bool better_detail(const Layout& next, const Layout& best, u64 tokens_per_tile) noexcept {
    if (next.effective_pixels != best.effective_pixels) {
        return next.effective_pixels > best.effective_pixels;
    }
    if (next.cropped_pixels != best.cropped_pixels) {
        return next.cropped_pixels < best.cropped_pixels;
    }
    return tokens_per_tile * next.grid_rows * next.grid_cols <
           tokens_per_tile * best.grid_rows * best.grid_cols;
}

} // namespace

Plan plan(u32 width, u32 height, const Config& c) noexcept {
    Plan result;
    if (width == 0 || height == 0) {
        return result;
    }
    if (!valid(c)) {
        result.status_ = Status::invalid_config;
        return result;
    }

    result.status_ = Status::no_feasible_grid;
    const u64 side = c.tile_size / c.patch_size / c.merge_factor;
    const u64 tokens = side * side;
    const u64 affordable = c.max_vision_tokens / tokens;
    const bool required = c.thumbnail == Thumbnail::required;
    if (affordable < c.min_tiles + static_cast<u32>(required)) {
        return result;
    }
    const u32 limit = static_cast<u32>((std::min)(u64{c.max_tiles}, affordable - required));
    const auto overview = [&]() noexcept {
        return detail::layout(width, height, c.tile_size, 1, 1, Fit::letterbox);
    };

    Layout reserved;
    u64 waste_budget = c.max_wasted_pixels;
    if (required) {
        reserved = overview();
        if (reserved.wasted_pixels > waste_budget) {
            return result;
        }
        waste_budget -= reserved.wasted_pixels;
    }

    for (u32 rows = 1; rows <= limit; ++rows) {
        const u32 first = (c.min_tiles + rows - 1) / rows;
        const u32 last = limit / rows;
        for (u32 cols = first; cols <= last; ++cols) {
            const u64 a = u64{cols} * height;
            const u64 b = u64{rows} * width;
            const Fraction error{a >= b ? a - b : b - a, u64{rows} * height};

            // The common height cancels. Each product is bounded by
            // UINT32_MAX * tile_limit^2, so this comparison is exact.
            const u64 left = error.numerator * result.grid_.grid_rows;
            const u64 right = result.error_.numerator * rows;
            if (left > right || (c.max_aspect_error && detail::less(*c.max_aspect_error, error))) {
                continue;
            }

            const auto layout = detail::layout(width, height, c.tile_size, rows, cols, c.fit);
            if (layout.wasted_pixels > waste_budget || layout.cropped_pixels > c.max_cropped_pixels) {
                continue;
            }
            if (result && left == right && !better_detail(layout, result.grid_, tokens)) {
                continue;
            }
            result.status_ = Status::ok;
            result.grid_ = layout;
            result.error_ = error;
        }
    }
    if (!result) {
        return result;
    }
    result.width_ = width;
    result.height_ = height;
    result.tile_size_ = c.tile_size;
    result.tokens_per_tile_ = tokens;
    if (required) {
        result.thumbnail_ = reserved;
    } else if (c.thumbnail == Thumbnail::automatic && result.grid_tiles() > 1 &&
               result.grid_tiles() < affordable) {
        const auto extra = overview();
        if (extra.wasted_pixels <= waste_budget - result.grid_.wasted_pixels) {
            result.thumbnail_ = extra;
        }
    }
    return result;
}

} // namespace vision_tiles
