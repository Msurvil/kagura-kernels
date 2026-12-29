#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace mxr {

using Bytes = std::span<const std::byte>;
using Buffer = std::span<std::byte>;

inline constexpr std::uint32_t group_size = 32;
inline constexpr std::size_t header_bytes = 64;
using HeaderBytes = std::array<std::byte, header_bytes>;

// Pass the previous return value as seed to continue a checksum.
std::uint32_t crc32c(Bytes bytes, std::uint32_t seed = 0) noexcept;

struct Shape {
    std::uint64_t num_rows;
    std::uint32_t row_dim;
};

// In-memory representation. Only encode() and decode() define the disk ABI.
struct Header {
    Shape shape;
    std::uint32_t alignment;
    std::uint64_t row_stride_bytes;
    std::uint64_t payload_offset;
    std::uint64_t metadata_offset;
    std::uint32_t metadata_size;
    std::uint32_t payload_crc32c;

    static Header make(Shape shape, std::uint32_t alignment = 64,
                       std::uint64_t metadata_size = 0);
    static Header decode(const HeaderBytes& bytes);
    [[nodiscard]] HeaderBytes encode() const;

    [[nodiscard]] std::uint32_t scales_per_row() const noexcept {
        return shape.row_dim / group_size;
    }
    [[nodiscard]] std::uint64_t data_per_row() const noexcept {
        return std::uint64_t{shape.row_dim} + scales_per_row();
    }
    [[nodiscard]] std::uint64_t file_size() const noexcept {
        return payload_offset + shape.num_rows * row_stride_bytes + metadata_size;
    }
};

} // namespace mxr
