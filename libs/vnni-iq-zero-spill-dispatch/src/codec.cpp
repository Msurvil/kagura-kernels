#include "internal.hpp"

#include <algorithm>

namespace vnni_iq {
namespace {

// Each strip contains 32 independent byte lanes. The first six groups
// occupy two three-bit fields per strip. Groups 6 and 7 split their top
// bit into the last strip, using every bit of the 96 bytes.
void put(Format f, std::uint8_t* row, std::size_t i, unsigned code) noexcept {
    if (f == Format::iq2) {
        row[i / 128 * 32 + i % 32] |= static_cast<std::uint8_t>(code << (2 * (i / 32 % 4)));
        return;
    }
    auto* lane = row + i / 256 * 96 + i % 32;
    const auto group = i / 32 % 8;
    if (group < 6) {
        lane[group / 2 * 32] |= static_cast<std::uint8_t>(code << (3 * (group % 2)));
    } else {
        lane[(group - 6) * 32] |= static_cast<std::uint8_t>((code & 3) << 6);
        lane[64] |= static_cast<std::uint8_t>((code >> 2) << group);
    }
}

} // namespace

Status pack(Format f, std::size_t rows, std::size_t columns,
            std::span<const std::uint8_t> indices, std::span<std::uint8_t> packed) noexcept {
    if (!valid_format(f) || columns > max_columns) return Status::invalid_shape;
    if (!rows || !columns) return Status::ok;
    const auto [n, bytes] = layout(f, columns);
    if (rows > indices.size() / n || rows > packed.size() / bytes) return Status::short_buffer;
    const unsigned levels = f == Format::iq2 ? 4 : 8;
    for (auto code : indices.first(rows * n))
        if (code >= levels) return Status::invalid_index;
    std::fill_n(packed.data(), rows * bytes, std::uint8_t{});
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t i = 0; i < n; ++i)
            put(f, packed.data() + r * bytes, i, indices[r * n + i]);
    return Status::ok;
}

} // namespace vnni_iq
