#pragma once

#include "vision_tiles/types.hpp"

namespace vision_tiles {

class Plan {
public:
    [[nodiscard]] Status status() const noexcept { return status_; }
    [[nodiscard]] explicit operator bool() const noexcept { return status_ == Status::ok; }
    [[nodiscard]] const Layout& grid() const noexcept { return grid_; }
    [[nodiscard]] const std::optional<Layout>& thumbnail() const noexcept { return thumbnail_; }
    [[nodiscard]] Fraction aspect_error() const noexcept { return error_; }
    [[nodiscard]] std::uint32_t grid_tiles() const noexcept {
        return grid_.grid_rows * grid_.grid_cols;
    }
    [[nodiscard]] std::uint32_t tile_count() const noexcept {
        return grid_tiles() + (thumbnail_ ? 1u : 0u);
    }
    [[nodiscard]] std::uint64_t tokens_per_tile() const noexcept { return tokens_per_tile_; }
    [[nodiscard]] std::uint64_t vision_tokens() const noexcept {
        return tokens_per_tile_ * tile_count();
    }
    [[nodiscard]] std::uint64_t wasted_pixels() const noexcept {
        return grid_.wasted_pixels + (thumbnail_ ? thumbnail_->wasted_pixels : 0);
    }

    // Zero-based row-major order followed by the overview, if present.
    // An invalid plan or out-of-range index returns nullopt.
    [[nodiscard]] std::optional<Tile> tile(std::uint32_t index) const noexcept;

private:
    friend Plan plan(std::uint32_t, std::uint32_t, const Config&) noexcept;
    Status status_ = Status::invalid_image;
    std::uint32_t width_ = 0, height_ = 0, tile_size_ = 0;
    std::uint64_t tokens_per_tile_ = 0;
    Fraction error_;
    Layout grid_;
    std::optional<Layout> thumbnail_;
};

// Exhaustive within the configured bounds. No dynamic storage or floating-point
// arithmetic is needed for selection or for tile lookup.
[[nodiscard]] Plan plan(std::uint32_t width, std::uint32_t height,
                        const Config& config = {}) noexcept;

} // namespace vision_tiles
