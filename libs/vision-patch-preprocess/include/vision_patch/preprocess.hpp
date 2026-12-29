// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace vision_patch {

struct Size {
    int width = 0;
    int height = 0;
    bool operator==(const Size&) const = default;
};

// RGBRGB... rows, with optional padding. Zero stride means tightly packed.
template<class Byte>
struct BasicImage {
    std::span<Byte> data;
    Size size;
    std::size_t stride = 0;  // bytes
};
using Image = BasicImage<const std::uint8_t>;
using MutableImage = BasicImage<std::uint8_t>;

enum class Backend { Auto, Scalar, AVX2 };  // AVX2 also requires FMA and OS support for YMM
enum class Filter { Bilinear, Bicubic };
enum class Status { Ok, InvalidArgument, BufferTooSmall, UnsupportedBackend };

[[nodiscard]] Backend native_backend() noexcept;

struct Grid {
    int rows = 0;
    int cols = 0;
    Size canvas;   // cols * tile_size by rows * tile_size
    Size content;  // aspect-preserving resize, centered at (left, top) in the canvas
    int left = 0;
    int top = 0;
};

// Minimize fractional padding, then maximize retained source area, then prefer
// fewer tiles, then fewer rows. Invalid inputs return a zero grid.
[[nodiscard]] Grid plan_grid(Size source, int tile_size, int max_tiles) noexcept;

// Opaque to callers. One block holds sampling coordinates and up to four cached
// horizontal RGB rows for eight consecutive output pixels. No special alignment needed.
struct ResizeBlock {
    int base[8];
    float fraction[8];
    float row[4][3][8];
};

[[nodiscard]] constexpr std::size_t resize_scratch_blocks(int dst_width) noexcept {
    return dst_width > 0 ? (static_cast<std::size_t>(dst_width) + 7) / 8 : 0;
}

// Half-pixel centers, replicated edges, one final round to nearest (ties up)
// and saturation to [0, 255]. Source, destination and scratch must be disjoint.
[[nodiscard]] Status resize_rgb_u8(Image source, MutableImage destination, Filter filter,
                                   std::span<ResizeBlock> scratch,
                                   Backend backend = Backend::Auto) noexcept;

// Resize into the planned content rectangle and fill its borders with black.
// Size scratch for grid.content.width. The canvas may have a padded row stride.
[[nodiscard]] Status resize_grid_rgb_u8(Image source, MutableImage canvas, const Grid& grid,
                                        Filter filter, std::span<ResizeBlock> scratch,
                                        Backend backend = Backend::Auto) noexcept;

// Zero-copy tile with the canvas stride. Invalid coordinates return an empty view.
[[nodiscard]] Image grid_tile(Image canvas, const Grid& grid, int row, int col) noexcept;

struct Normalization {
    std::array<float, 3> mean{};
    std::array<float, 3> stddev{1.0f, 1.0f, 1.0f};
};

// Every packer writes exactly width * height * 3 elements. Input and output
// must be disjoint. FP16 outputs are IEEE binary16 bits, round-to-nearest-even.
[[nodiscard]] Status rgb_u8_to_nchw_f32_norm(Image source, std::span<float> output,
                                              const Normalization& norm = {},
                                              Backend backend = Backend::Auto) noexcept;
[[nodiscard]] Status rgb_u8_to_nchw_f16_norm(Image source, std::span<std::uint16_t> output,
                                              const Normalization& norm = {},
                                              Backend backend = Backend::Auto) noexcept;

// Patches in raster order. Inside each patch the order is [y][x][RGB].
// Patch width and height must divide the respective image dimensions.
[[nodiscard]] Status rgb_u8_to_patches_f32_norm(Image source, std::span<float> output,
                                                 Size patch, const Normalization& norm = {},
                                                 Backend backend = Backend::Auto) noexcept;
[[nodiscard]] Status rgb_u8_to_patches_f16_norm(Image source, std::span<std::uint16_t> output,
                                                 Size patch, const Normalization& norm = {},
                                                 Backend backend = Backend::Auto) noexcept;

}  // namespace vision_patch
