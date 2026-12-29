#include "support.hpp"

#include <algorithm>

namespace test {

void verify(wpk::Shape s) {
    const auto l = test::layout(s);
    const auto r = s.row_interleave;
    const auto b = s.block_bytes;
    const auto width = s.k_tile_blocks ? s.k_tile_blocks : s.k_blocks;
    const auto stride = s.k_tile_blocks ? (width * b * r + 63) / 64 * 64 : width * b * r;
    CHECK(l.tile_stride == stride);
    CHECK(l.groups == (s.rows + r - 1) / r);
    CHECK(l.tiles_per_group == (s.k_blocks + width - 1) / width);
    CHECK(l.group_stride == stride * l.tiles_per_group);
    CHECK(l.packed_bytes == 64 + l.groups * l.group_stride);

    test::Bytes raw(l.raw_bytes);
    test::fill_bytes(raw);
    test::Bytes storage(l.packed_bytes + 63, std::byte{0xcd});
    const auto misalignment = reinterpret_cast<std::uintptr_t>(storage.data()) % 64;
    auto packed = std::span{storage}.subspan((64 - misalignment) % 64, l.packed_bytes);
    CHECK(wpk::pack(s, raw, packed) == wpk::Status::ok);

    // Generate the wire order independently, including every absent lane and slack byte.
    std::size_t pos = 64;
    for (std::size_t base = 0; base < s.rows; base += r) {
        for (std::size_t first = 0; first < s.k_blocks; first += width) {
            if (s.k_tile_blocks) CHECK(reinterpret_cast<std::uintptr_t>(packed.data() + pos) % 64 == 0);
            const auto end = pos + stride;
            for (auto k = first; k < first + width; ++k) {
                for (auto row = base; row < base + r; ++row) {
                    const bool valid = row < s.rows && k < s.k_blocks;
                    if (valid) CHECK(l.offset(row, k) == pos - 64);
                    for (std::size_t j = 0; j < b; ++j) {
                        const auto expected = valid ? raw[(row * s.k_blocks + k) * b + j] : std::byte{};
                        CHECK(packed[pos++] == expected);
                    }
                }
            }
            while (pos < end) CHECK(packed[pos++] == std::byte{});
        }
    }
    CHECK(pos == packed.size());
}

} // namespace test

int main() {
    for (auto r : test::factors)
        for (auto b : test::widths)
            for (auto t : {0u, 1u, 3u, 5u, 16u})
                test::verify({13, 11, b, r, t});
}
