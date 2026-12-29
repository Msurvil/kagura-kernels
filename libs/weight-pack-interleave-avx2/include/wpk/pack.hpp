#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace wpk {

inline constexpr std::size_t header_bytes = 64;
inline constexpr std::size_t tile_alignment = 64;

enum class Status {
    ok, invalid_shape, overflow, short_input, short_output, overlap,
    invalid_header, header_crc_mismatch, payload_crc_mismatch
};

enum class Backend { automatic, portable };

struct Shape {
    std::uint64_t rows;
    std::uint64_t k_blocks;
    std::uint32_t block_bytes;
    std::uint32_t row_interleave;
    // Zero selects a dense stream. Positive values select full, 64-byte padded tiles.
    std::uint32_t k_tile_blocks = 0;
    bool operator==(const Shape&) const = default;
};

struct Layout {
    Shape shape;
    std::size_t raw_bytes;
    std::size_t groups;
    std::size_t tiles_per_group;
    std::size_t tile_stride;
    std::size_t group_stride;
    std::size_t payload_bytes;
    std::size_t packed_bytes;

    // Relative to the payload. Requires row < rows and k < k_blocks.
    [[nodiscard]] constexpr std::size_t offset(std::size_t row, std::size_t k) const noexcept {
        const auto r = shape.row_interleave;
        const auto t = shape.k_tile_blocks;
        return (row / r) * group_stride + (t ? (k / t) * tile_stride : 0)
             + ((t ? k % t : k) * r + row % r) * shape.block_bytes;
    }
};

[[nodiscard]] bool avx2_available() noexcept;
[[nodiscard]] std::uint32_t crc32c(std::span<const std::byte> bytes,
                                  Backend backend = Backend::automatic) noexcept;

[[nodiscard]] Status describe(Shape shape, Layout& result) noexcept;
// Validates both checksums. On failure, result is unchanged.
[[nodiscard]] Status inspect(std::span<const std::byte> packed, Layout& result,
                             Backend backend = Backend::automatic) noexcept;

// Only the required prefixes are used. They must be disjoint.
// All checks finish before the first destination write.
[[nodiscard]] Status pack(Shape shape, std::span<const std::byte> raw,
                          std::span<std::byte> packed,
                          Backend backend = Backend::automatic) noexcept;
[[nodiscard]] Status unpack(std::span<const std::byte> packed, std::span<std::byte> raw,
                            Backend backend = Backend::automatic) noexcept;

} // namespace wpk
