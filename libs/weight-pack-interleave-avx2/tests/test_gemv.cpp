#include "support.hpp"

#include <bit>

namespace test {

std::int32_t weight(std::byte w) {
    return std::bit_cast<std::int8_t>(w);
}

void gemv(wpk::Shape s) {
    const auto l = test::layout(s);
    test::Bytes raw(l.raw_bytes), packed(l.packed_bytes), x(s.k_blocks * 32);
    test::fill_bytes(raw);
    test::fill_bytes(x, 99);
    for (auto& v : x) v &= std::byte{127};
    for (std::size_t i = 0; i < raw.size(); i += 34) {
        raw[i + 32] &= std::byte{15};
        raw[i + 33] = std::byte{};
    }
    CHECK(wpk::pack(s, raw, packed) == wpk::Status::ok);
    std::vector<std::int32_t> expected(s.rows), actual(l.groups * s.row_interleave);
    for (std::size_t row = 0; row < s.rows; ++row) {
        for (std::size_t i = 0; i < x.size(); ++i) {
            const auto* block = raw.data() + (row * s.k_blocks + i / 32) * 34;
            expected[row] += test::weight(block[i % 32]) * std::to_integer<int>(x[i])
                           * std::to_integer<int>(block[32]);
        }
    }
    const auto width = s.k_tile_blocks ? s.k_tile_blocks : s.k_blocks;
    for (std::size_t g = 0; g < l.groups; ++g) {
        for (std::size_t t = 0; t < l.tiles_per_group; ++t) {
            const auto* p = packed.data() + 64 + g * l.group_stride + t * l.tile_stride;
            for (std::size_t k = 0; k < width && t * width + k < s.k_blocks; ++k) {
                const auto* activation = x.data() + (t * width + k) * 32;
                for (std::size_t j = 0; j < s.row_interleave; ++j, p += 34) {
                    int dot = 0;
                    for (std::size_t i = 0; i < 32; ++i)
                        dot += test::weight(p[i]) * std::to_integer<int>(activation[i]);
                    actual[g * s.row_interleave + j] += dot * std::to_integer<int>(p[32]);
                }
            }
        }
    }
    expected.resize(actual.size());
    CHECK(actual == expected);
}

} // namespace test

int main() {
    for (auto r : test::factors)
        for (auto t : {0u, 1u, 7u, 16u})
            test::gemv({23, 37, 34, r, t});
}
