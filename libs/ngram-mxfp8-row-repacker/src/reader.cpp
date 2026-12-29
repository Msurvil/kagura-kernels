#include "detail.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace mxr {
namespace {
void check_zero(Bytes bytes) {
    if (std::any_of(bytes.begin(), bytes.end(), [](std::byte b) { return b != std::byte{}; }))
        throw std::runtime_error("nonzero MXR1 padding");
}
} // namespace

void detail::check_gap(const Source& input, const Header& h) {
    if (h.payload_offset == header_bytes) return;
    std::array<std::byte, 4096 - header_bytes> gap;
    input.read_at(header_bytes, gap);
    check_zero(gap);
}

void detail::check_padding(Bytes rows, const Header& h) {
    if (h.data_per_row() == h.row_stride_bytes) return;
    const auto stride = static_cast<std::size_t>(h.row_stride_bytes);
    const auto width = static_cast<std::size_t>(h.data_per_row());
    while (!rows.empty()) {
        check_zero(rows.subspan(width, stride - width));
        rows = rows.subspan(stride);
    }
}

void detail::check_crc(std::uint32_t crc, const Header& h) {
    if (crc != h.payload_crc32c)
        throw std::runtime_error("MXR1 payload CRC32C mismatch");
}

RowReader::RowReader(const Source& source) : source_(source) {
    HeaderBytes bytes;
    source.read_at(0, bytes);
    header_ = Header::decode(bytes);
    if (source.size() != header_.file_size())
        throw std::runtime_error("MXR1 file length mismatch");
}

RowView RowReader::read_row(std::uint64_t index, Buffer buffer) const {
    if (index >= header_.shape.num_rows)
        throw std::out_of_range("MXR1 row index out of bounds");
    if (buffer.size() < header_.data_per_row())
        throw std::length_error("row buffer too short");
    const auto data = buffer.first(static_cast<std::size_t>(header_.data_per_row()));
    source_.read_at(header_.payload_offset + index * header_.row_stride_bytes, data);
    return {data.first(header_.shape.row_dim), data.last(header_.scales_per_row())};
}

void RowReader::verify(Buffer scratch) const {
    if (scratch.size() < header_.row_stride_bytes)
        throw std::length_error("verification buffer must hold one stride");
    detail::check_gap(source_, header_);
    const auto stride = static_cast<std::size_t>(header_.row_stride_bytes);
    const auto capacity = scratch.size() / stride;
    std::uint32_t crc = 0;
    for (std::uint64_t row = 0; row < header_.shape.num_rows;) {
        const auto n = std::min<std::uint64_t>(header_.shape.num_rows - row, capacity);
        auto chunk = scratch.first(static_cast<std::size_t>(n) * stride);
        source_.read_at(header_.payload_offset + row * stride, chunk);
        detail::check_padding(chunk, header_);
        crc = crc32c(chunk, crc);
        row += n;
    }
    detail::check_crc(crc, header_);
}

} // namespace mxr
