#include "test.hpp"

#include <limits>

namespace test {

void cases() {
    using U64 = std::uint64_t;
    using gsv::Code;
    // Expected bytes for a row of 256 elements, keyed by the numeric disk tag.
    constexpr std::uint32_t row[]{
        1024, 512, 144, 160, 0, 0, 176, 192, 272, 288,
        84, 110, 144, 176, 210, 292, 66, 74, 98, 50,
        144, 110, 82, 136, 256, 512, 1024, 2048, 2048, 56,
        512, 0, 0, 0, 54, 66, 0, 0, 0, 136, 144, 36
    };
    for (std::uint32_t type = 0; type < std::size(row); ++type) {
        if (!row[type]) {
            test::rejects(Code::dtype, [&] { (void)gsv::layout(type); });
            continue;
        }
        const U64 shape[]{512, 3, 5, 7};
        CHECK(gsv::tensor_bytes(type, shape) == row[type] * 210);
        const auto block = gsv::layout(type);
        const U64 single[]{block.elements};
        CHECK(gsv::tensor_bytes(type, single) == block.bytes);
        if (block.elements > 1) {
            const U64 crossed_rows[]{block.elements / 2, 2};
            test::rejects(Code::shape, [&] { (void)gsv::tensor_bytes(type, crossed_rows); });
        }
    }
    constexpr U64 max = std::numeric_limits<U64>::max();
    const U64 largest[]{max / 8};
    CHECK(gsv::tensor_bytes(28, largest) == max - 7);
    const U64 row_overflow[]{max / 8 + 1}, product_overflow[]{2, 1, 1, max / 2 + 1};
    test::rejects(Code::overflow, [&] { (void)gsv::tensor_bytes(28, row_overflow); });
    test::rejects(Code::overflow, [&] { (void)gsv::tensor_bytes(24, product_overflow); });
    test::rejects(Code::shape, [] { (void)gsv::tensor_bytes(0, {}); });
    const U64 rank5[]{32, 2, 3, 4, 1}, zero[]{32, 0};
    test::rejects(Code::shape, [&] { (void)gsv::tensor_bytes(1, rank5); });
    test::rejects(Code::shape, [&] { (void)gsv::tensor_bytes(2, zero); });
    test::rejects(Code::dtype, [] { (void)gsv::layout(0xffffffffu); });
}

} // namespace test

int main() { return test::run(test::cases); }
