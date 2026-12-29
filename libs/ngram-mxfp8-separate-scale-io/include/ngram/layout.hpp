#pragma once

#include <cstdint>

namespace ngram {

using RowId = std::uint64_t;
using Byte = std::uint8_t;
inline constexpr std::uint64_t sector_bytes = 4096;
inline constexpr std::uint64_t group_width = 32;

enum class Tensor { codes, scales };

struct ByteRange {
    std::uint64_t offset;
    std::uint64_t size;

    constexpr std::uint64_t end() const noexcept { return offset + size; }
    bool operator==(const ByteRange&) const = default;
};

struct RowSlice {
    ByteRange bytes;
    ByteRange window;

    constexpr std::uint64_t slice_offset() const noexcept {
        return bytes.offset - window.offset;
    }
};

// Each tensor starts at byte zero of its own file. Only the tail is padded.
class SeparateScaleLayout {
public:
    SeparateScaleLayout(std::uint64_t rows, std::uint64_t dimension);

    std::uint64_t rows() const noexcept { return rows_; }
    std::uint64_t dimension() const noexcept { return dimension_; }
    std::uint64_t row_bytes(Tensor tensor) const noexcept {
        return tensor == Tensor::codes ? dimension_ : dimension_ / group_width;
    }
    std::uint64_t payload_bytes(Tensor tensor) const noexcept {
        return rows_ * row_bytes(tensor);
    }
    std::uint64_t file_bytes(Tensor tensor) const noexcept;
    RowSlice slice(Tensor tensor, RowId row) const;
    bool operator==(const SeparateScaleLayout&) const = default;

private:
    std::uint64_t rows_;
    std::uint64_t dimension_;
};

} // namespace ngram
