#include "test.hpp"

#include <sstream>

int main() {
    constexpr std::string_view sample = "123456789";
    CHECK(imatrix::crc32c(std::as_bytes(std::span(sample))) == 0xe3069283u);
    CHECK(imatrix::crc32c({}) == 0);
    CHECK(imatrix::decode(imatrix::encode({})).tensors().empty());

    // Fixed little-endian IMX1 fixture for a single activation x = 1.
    constexpr unsigned char fixture[] = {
        0x49,0x4d,0x58,0x31, 1,0,0,0, 1,0,0,0, 0xd8,0xc8,0x11,0xe7,
        1,0,1,0, 1,0,0,0, 1,0,0,0,0,0,0,0, 'x',0x58,0x60,0x2a,0xdd,
        0x25,1,4, 0x62,0x61,0x87,0x6e
    };
    imatrix::Collector basic;
    constexpr float one[] = {1};
    basic.add_tensor("x", 1).add(one);
    const auto bytes = imatrix::encode(basic);
    CHECK(std::ranges::equal(bytes, std::as_bytes(std::span(fixture))));
    CHECK(imatrix::decode(bytes).at("x").importance(0) == 1);

    imatrix::Collector stats;
    constexpr float mixed[] = {0, 0x1p27f, 0x1p-149f, -0.5f, 0, 1, 0x1.fffffep127f, 1, 0, 1, 0, 2};
    stats.add_tensor("unused", 25);
    stats.add_tensor(std::string(65535, 'y'), 1).add(one);
    for (unsigned flags = 0; flags < 8; ++flags) {
        imatrix::Options options{flags & 1 ? imatrix::Summation::exact : imatrix::Summation::fp64,
                                 bool(flags & 2), bool(flags & 4)};
        stats.add_tensor("blk." + std::to_string(flags), 4, options).add(mixed);
    }
    const auto encoded = imatrix::encode(stats);
    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    imatrix::write(stream, stats);
    const auto str = stream.str();
    CHECK(std::ranges::equal(encoded, std::as_bytes(std::span(str))));
    auto restored = imatrix::read(stream);
    CHECK(imatrix::encode(restored) == encoded);
    CHECK(imatrix::encode(imatrix::decode(encoded)) == encoded);
    for (auto& [name, t] : stats.tensors()) {
        const auto& other = restored.at(name);
        CHECK(other.options() == t.options() && other.n_tokens() == t.n_tokens());
        CHECK(test::same(t.sum_sq(), other.sum_sq()));
        CHECK(test::same(t.mean(), other.mean()));
        CHECK(test::same(t.m2(), other.m2()));
        CHECK(test::same(t.max_abs(), other.max_abs()));
    }
    // Two unit squares are invisible in the initial rounded total.
    constexpr float extra[] = {0, 0x1p-149f, 0, 0};
    restored.at("blk.7").add(extra);
    CHECK(restored.at("blk.7").sum_sq()[1] == 0x1p54 + 4);
    stats.at("blk.7").add(extra);
    CHECK(imatrix::encode(restored) == imatrix::encode(stats));
}
