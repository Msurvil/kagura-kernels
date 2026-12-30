#include "vision_tiles/planner.hpp"
#include "detail.hpp"

#include <algorithm>
#include <numeric>

namespace vision_tiles {
namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

// Floor(position * original / resized). A very long crop can exceed 32 bits
// before clipping. Search only in that case to avoid a wider-than-64-bit product.
u32 source_edge(u64 position, u32 original, u64 resized) noexcept {
    if (resized <= (std::numeric_limits<u32>::max)()) {
        return static_cast<u32>(position * original / resized);
    }
    u32 low = 0, high = original;
    while (low < high) {
        const u32 mid = std::midpoint(high, low);
        if (detail::less({position, resized}, {mid, original})) {
            high = mid - 1;
        } else {
            low = mid;
        }
    }
    return low;
}

Rect source_rect(const Layout& layout, Rect visible, u32 width, u32 height) noexcept {
    const u64 x = layout.crop_x + (visible.x0 - layout.content.x0);
    const u64 y = layout.crop_y + (visible.y0 - layout.content.y0);
    const u64 right = layout.resized_w - x - (visible.x1 - visible.x0);
    const u64 bottom = layout.resized_h - y - (visible.y1 - visible.y0);
    // Floor the excluded margins to round the covered interval outwards.
    return {source_edge(x, width, layout.resized_w),
            source_edge(y, height, layout.resized_h),
            width - source_edge(right, width, layout.resized_w),
            height - source_edge(bottom, height, layout.resized_h)};
}

u64 scaled(u64 product, u32 divisor, Fit fit) noexcept {
    if (fit == Fit::crop) {
        return 1 + (product - 1) / divisor;
    }
    return (std::max)(u64{1}, (product + divisor / 2) / divisor);
}

} // namespace

Layout detail::layout(u32 width, u32 height, u32 tile_size,
                      u32 rows, u32 cols, Fit fit) noexcept {
    const u32 canvas_w = cols * tile_size;
    const u32 canvas_h = rows * tile_size;
    const u64 by_height = u64{width} * canvas_h;
    const u64 by_width = u64{height} * canvas_w;
    const bool match_width = (by_height >= by_width) == (fit == Fit::letterbox);

    Layout result;
    result.grid_rows = rows;
    result.grid_cols = cols;
    result.resized_w = match_width ? canvas_w : scaled(by_height, height, fit);
    result.resized_h = match_width ? scaled(by_width, width, fit) : canvas_h;
    if (fit == Fit::letterbox) {
        const auto w = static_cast<u32>(result.resized_w);
        const auto h = static_cast<u32>(result.resized_h);
        const u32 x = (canvas_w - w) / 2;
        const u32 y = (canvas_h - h) / 2;
        result.content = {x, y, x + w, y + h};
        result.source_roi = {0, 0, width, height};
    } else {
        result.crop_x = (result.resized_w - canvas_w) / 2;
        result.crop_y = (result.resized_h - canvas_h) / 2;
        result.content = {0, 0, canvas_w, canvas_h};
        result.source_roi = source_rect(result, result.content, width, height);
    }
    const u64 source_pixels = result.source_roi.area();
    result.effective_pixels = (std::min)(result.content.area(), source_pixels);
    result.wasted_pixels = u64{canvas_w} * canvas_h - result.effective_pixels;
    result.cropped_pixels = u64{width} * height - source_pixels;
    return result;
}

std::optional<Tile> Plan::tile(u32 index) const noexcept {
    if (index >= tile_count()) {
        return std::nullopt;
    }
    Tile out;
    out.tile_id = index;
    out.is_thumbnail = index == grid_tiles();
    const auto& layout = out.is_thumbnail ? *thumbnail_ : grid_;
    if (!out.is_thumbnail) {
        out.row_idx = index / layout.grid_cols;
        out.col_idx = index % layout.grid_cols;
    }

    const u32 x = out.col_idx * tile_size_;
    const u32 y = out.row_idx * tile_size_;
    const Rect visible{(std::max)(x, layout.content.x0), (std::max)(y, layout.content.y0),
                       (std::min)(x + tile_size_, layout.content.x1),
                       (std::min)(y + tile_size_, layout.content.y1)};
    if (visible.x0 >= visible.x1 || visible.y0 >= visible.y1) {
        out.padding[0] = {0, 0, tile_size_, tile_size_};
        out.padding_count = 1;
        return out;
    }

    out.source_roi = source_rect(layout, visible, width_, height_);
    out.content = {visible.x0 - x, visible.y0 - y, visible.x1 - x, visible.y1 - y};
    // A fit always fills at least one axis, so there are at most two strips.
    const Rect& c = out.content;
    if (c.y0 > 0) {
        out.padding[out.padding_count++] = {0, 0, tile_size_, c.y0};
    }
    if (c.y1 < tile_size_) {
        out.padding[out.padding_count++] = {0, c.y1, tile_size_, tile_size_};
    }
    if (c.x0 > 0) {
        out.padding[out.padding_count++] = {0, 0, c.x0, tile_size_};
    }
    if (c.x1 < tile_size_) {
        out.padding[out.padding_count++] = {c.x1, 0, tile_size_, tile_size_};
    }
    return out;
}

} // namespace vision_tiles
