#include "support.hpp"

namespace test {

void reseal(std::span<std::byte> encoded) {
    const auto crc = wpk::crc32c(encoded.first(60));
    for (unsigned i = 0; i < 4; ++i)
        encoded[60 + i] = static_cast<std::byte>((crc >> (8 * i)) & 255u);
}

} // namespace test

int main() {
    const auto l = test::layout({3, 5, 17, 4, 3});
    test::Bytes raw(l.raw_bytes), packed(l.packed_bytes);
    test::fill_bytes(raw);
    CHECK(wpk::pack(l.shape, raw, packed) == wpk::Status::ok);
    const test::Bytes sentinel(raw.size(), std::byte{0x3c});
    auto output = sentinel;
    wpk::Layout result{};
    for (std::size_t i = 0; i < packed.size(); ++i) {
        packed[i] ^= std::byte{0x40};
        const auto expected = i < 4 ? wpk::Status::invalid_header :
            i < 64 ? wpk::Status::header_crc_mismatch : wpk::Status::payload_crc_mismatch;
        CHECK(wpk::inspect(packed, result) == expected);
        CHECK(result.packed_bytes == 0);
        CHECK(wpk::unpack(packed, output) == expected);
        CHECK(output == sentinel);
        packed[i] ^= std::byte{0x40};
    }
    for (auto i : {4, 15, 23, 28, 36, 40, 48}) {
        auto forged = packed;
        forged[i] ^= std::byte{0x80};
        test::reseal(forged);
        CHECK(wpk::unpack(forged, output) == wpk::Status::invalid_header);
        CHECK(output == sentinel);
    }
}
