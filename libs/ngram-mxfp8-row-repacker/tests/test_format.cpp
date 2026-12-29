#include "test.hpp"

namespace test {
namespace {
std::uint32_t reference_crc(Bytes bytes) {
    auto state = 0xffffffffu;
    for (auto value : bytes) {
        state ^= std::to_integer<unsigned>(value);
        for (int i = 0; i < 8; ++i) {
            const bool bit = state & 1;
            state >>= 1;
            if (bit) state ^= 0x82f63b78u;
        }
    }
    return ~state;
}
} // namespace

void run() {
    CHECK(crc32c({}) == 0);
    constexpr char digits[] = "123456789";
    CHECK(crc32c(std::as_bytes(std::span{digits, 9})) == 0xe3069283u);
    const auto input = pattern(8197);
    const auto expected = reference_crc(input);
    for (auto n : {0u, 1u, 7u, 8u, 9u, 127u, 8197u})
        CHECK(crc32c(Bytes{input}.subspan(n), crc32c(Bytes{input}.first(n))) == expected);

    auto h = Header::make({3, 96}, 64, 7);
    h.payload_crc32c = 0x12345678u;
    const auto encoded = h.encode();
    const unsigned char golden[] = {
        0x4d,0x58,0x52,0x31, 1,0,64,0, 3,0,0,0,0,0,0,0,
        96,0,0,0, 32,0,0,0, 128,0,0,0,0,0,0,0,
        64,0,0,0, 0x78,0x56,0x34,0x12, 64,0,0,0,0,0,0,0,
        0xc0,1,0,0,0,0,0,0, 7,0,0,0, 0x8e,0x90,0x16,0x58
    };
    CHECK(equal(encoded, std::as_bytes(std::span{golden})));
    CHECK(Header::decode(encoded).file_size() == 455);
    for (std::size_t i = 0; i < 64; ++i) {
        auto bad = encoded;
        bad[i] ^= std::byte{1};
        fails([&] { Header::decode(bad); });
    }
    for (auto pos : {0u, 4u, 6u, 16u, 20u, 24u, 32u, 40u, 48u}) {
        auto bad = encoded;
        bad[pos] ^= std::byte{1};
        const auto valid_crc = reference_crc(Bytes{bad}.first(60));
        for (int j = 0; j < 4; ++j)
            bad[60 + j] = static_cast<std::byte>((valid_crc >> (8 * j)) & 255);
        fails([&] { Header::decode(bad); });
    }
    fails([&] { Header::make({2, 0}); });
    fails([&] { Header::make({2, 31}); });
    fails([&] { Header::make({2, 32}, 128); });
    fails([&] { Header::make({1, 32}, 64, 1ull << 32); });
    constexpr auto max_rows = (std::uint64_t{1} << 57) - 2;
    CHECK(Header::make({max_rows, 32}).file_size() == (1ull << 63) - 64);
    fails([&] { Header::make({max_rows + 1, 32}); });
    CHECK(Header::make({1, 0xffffffe0u}, 4096).row_stride_bytes > (1ull << 32));
}
} // namespace test
