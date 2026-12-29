#pragma once

#include "wpk/pack.hpp"

#include <algorithm>
#include <cstring>

namespace wpk::detail {

using Byte = std::byte;

#ifdef WPK_HAS_AVX2
void interleave_avx2(const Layout&, const Byte*, Byte*, bool inverse) noexcept;
std::uint32_t crc_avx2(std::span<const Byte>) noexcept;
#endif

// Each call sees a rectangular piece of the raw matrix and one contiguous tile.
// No address is formed for a missing raw row or for an empty matrix.
template<bool Inverse, class Kernel>
void visit_tiles(const Layout& l, const Byte* src, Byte* dst, Kernel kernel) noexcept {
    if (l.raw_bytes == 0) return;
    const auto& s = l.shape;
    const auto k_blocks = static_cast<std::size_t>(s.k_blocks);
    const auto height = s.row_interleave;
    const auto width = s.k_tile_blocks ? s.k_tile_blocks : k_blocks;
    const auto row_bytes = k_blocks * s.block_bytes;
    for (std::size_t g = 0; g < l.groups; ++g) {
        const auto row = g * height;
        const auto rows = std::min<std::size_t>(height, static_cast<std::size_t>(s.rows) - row);
        for (std::size_t t = 0; t < l.tiles_per_group; ++t) {
            const auto k = t * width;
            const auto blocks = std::min(width, k_blocks - k);
            const auto raw = row * row_bytes + k * s.block_bytes;
            const auto tile = g * l.group_stride + t * l.tile_stride;
            if constexpr (Inverse) {
                kernel(src + tile, dst + raw, row_bytes, rows, blocks);
            } else {
                // A partial group has gaps in every K block. All other padding is a suffix.
                const auto used = rows == height ? blocks * height * s.block_bytes : 0;
                if (used < l.tile_stride) {
                    std::memset(dst + tile + used, 0, l.tile_stride - used);
                }
                kernel(src + raw, dst + tile, row_bytes, rows, blocks);
            }
        }
    }
}

template<bool Inverse>
void copy_tile(const Byte* src, Byte* dst, std::size_t row_bytes, std::size_t rows,
               std::size_t blocks, std::size_t height, std::size_t bytes) noexcept {
    for (std::size_t k = 0; k < blocks; ++k) {
        for (std::size_t j = 0; j < rows; ++j) {
            const auto raw = j * row_bytes + k * bytes;
            const auto tile = (k * height + j) * bytes;
            if constexpr (Inverse) {
                std::memcpy(dst + raw, src + tile, bytes);
            } else {
                std::memcpy(dst + tile, src + raw, bytes);
            }
        }
    }
}

} // namespace wpk::detail
