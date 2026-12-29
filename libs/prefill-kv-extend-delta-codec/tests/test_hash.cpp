#include "support.hpp"

#include <numeric>

int main() {
    using kvextend::Byte;
    const std::array<Byte, 3> abc{'a', 'b', 'c'};
    CHECK(std::ranges::equal(kvextend::sha256({}), test::hex(
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")));
    CHECK(std::ranges::equal(kvextend::sha256(abc), test::hex(
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")));
    kvextend::Sha256 million;
    const std::vector<Byte> chunk(1000, 'a');
    for (int i = 0; i < 1000; ++i) {
        million.update(chunk);
    }
    CHECK(std::ranges::equal(million.digest(), test::hex(
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0")));

    std::array<Byte, 256> sequence{};
    std::iota(sequence.begin(), sequence.end(), 0);
    struct Vector {
        std::size_t length;
        std::string_view expected;
    };
    constexpr Vector vectors[]{
        {55,  "463eb28e72f82e0a96c0a4cc53690c571281131f672aa229e0d45ae59b598b59"},
        {56,  "da2ae4d6b36748f2a318f23e7ab1dfdf45acdc9d049bd80e59de82a60895f562"},
        {63,  "29af2686fd53374a36b0846694cc342177e428d1647515f078784d69cdb9e488"},
        {64,  "fdeab9acf3710362bd2658cdc9a29e8f9c757fcf9811603a8c447cd1d9151108"},
        {65,  "4bfd2c8b6f1eec7a2afeb48b934ee4b2694182027e6d0fc075074f2fabb31781"},
        {119, "da18797ed7c3a777f0847f429724a2d8cd5138e6ed2895c3fa1a6d39d18f7ec6"},
        {120, "f52b23db1fbb6ded89ef42a23ce0c8922c45f25c50b568a93bf1c075420bbb7c"},
        {128, "471fb943aa23c511f6f72f8d1652d9c880cfa392ad80503120547703e56a2be5"}
    };
    for (const auto& v : vectors) {
        const auto input = std::span(sequence).first(v.length);
        const auto expected = test::hex(v.expected);
        CHECK(std::ranges::equal(kvextend::sha256(input), expected));
        for (std::size_t split = 0; split <= v.length; ++split) {
            kvextend::Sha256 stream;
            stream.update(input.first(split));
            CHECK(stream.digest() == kvextend::sha256(input.first(split)));
            stream.update({});
            stream.update(input.subspan(split));
            CHECK(std::ranges::equal(stream.digest(), expected));
        }
    }
    const std::array<Byte, 9> digits{'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    CHECK(kvextend::crc32c({}) == 0);
    CHECK(kvextend::crc32c(digits) == 0xe3069283u);
}
