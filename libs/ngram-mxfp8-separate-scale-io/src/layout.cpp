#include "ngram/layout.hpp"

#include <limits>
#include <stdexcept>

namespace ngram {
namespace {

constexpr std::uint64_t align_down(std::uint64_t value) noexcept {
    return value - value % sector_bytes;
}

constexpr std::uint64_t align_up(std::uint64_t value) noexcept {
    return align_down(value + sector_bytes - 1);
}

} // namespace

SeparateScaleLayout::SeparateScaleLayout(std::uint64_t rows, std::uint64_t dimension)
    : rows_(rows), dimension_(dimension) {
    if (!rows || !dimension || dimension % group_width != 0) {
        throw std::invalid_argument("expected positive V and a positive multiple of 32 for D");
    }
    // Both file APIs use signed offsets. The code tensor is always the larger one.
    constexpr auto limit = align_down(std::numeric_limits<std::int64_t>::max());
    if (rows > limit / dimension) {
        throw std::overflow_error("padded tensor exceeds the file offset range");
    }
}

std::uint64_t SeparateScaleLayout::file_bytes(Tensor tensor) const noexcept {
    return align_up(payload_bytes(tensor));
}

RowSlice SeparateScaleLayout::slice(Tensor tensor, RowId row) const {
    if (row >= rows_) {
        throw std::out_of_range("row outside table");
    }
    const auto width = row_bytes(tensor);
    const ByteRange bytes{row * width, width};
    const auto begin = align_down(bytes.offset);
    return {bytes, {begin, align_up(bytes.end()) - begin}};
}

} // namespace ngram
