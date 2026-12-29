#include "support.hpp"

#include <limits>

namespace test {

template<class Block>
void verify_bounds() {
    using limits = std::numeric_limits<float>;
    test::samples x{}, w{}, decoded{};
    const Block zero{};
    Block block;
    block.bytes.fill(0xee);
    const auto before = block.bytes;
    std::array<float, iq::block_size + 1> longer{};
    const auto shorter = std::span{x}.first(255);
    CHECK(!iq::encode(shorter, block));
    CHECK(!iq::encode(longer, block));
    CHECK(!iq::encode(x, block, shorter));
    CHECK(!iq::encode(x, block, longer));
    CHECK(!iq::encode(x, block, {}, {0}));
    CHECK(!iq::encode(x, block, {}, {1, static_cast<iq::backend>(97)}));
    w.back() = -0.25f;
    CHECK(!iq::encode(x, block, w));
    for (float bad : {limits::infinity(), -limits::infinity(), limits::quiet_NaN()}) {
        x.back() = bad;
        CHECK(!iq::encode(x, block));
        x.back() = 0;
        w.back() = bad;
        CHECK(!iq::encode(x, block, w));
    }
    CHECK(before == block.bytes);
    CHECK(!iq::decode(zero, longer));
    CHECK(!iq::decode(zero, shorter));
    decoded.fill(7);
    const auto original = decoded;
    for (std::uint32_t bits : {0x7fc00000u, 0x7f800000u, 0xbf800000u, 0x7f7fffffu}) {
        for (unsigned i = 0; i < 4; ++i) {
            block.bytes[i] = static_cast<std::uint8_t>(bits >> (8 * i));
        }
        CHECK(!iq::decode(block, decoded));
        CHECK(decoded == original);
    }

    CHECK(iq::encode(x, block));
    CHECK(block.bytes == zero.bytes);
    x.fill(1);
    w.fill(0);
    CHECK(iq::encode(x, block, w));
    CHECK(block.bytes == zero.bytes);
    CHECK(iq::decode(block, decoded));
    CHECK(decoded == w);

    for (float magnitude : {limits::max(), limits::min(), limits::denorm_min(), 1.0f}) {
        for (unsigned i = 0; i < x.size(); ++i) {
            x[i] = i % 2 == 0 ? magnitude : -magnitude;
            w[i] = i % 3 == 0 ? limits::max() : limits::denorm_min();
        }
        CHECK(iq::encode(x, block, w));
        CHECK(iq::decode(block, decoded));
        const auto result = iq::evaluate(x, decoded, w);
        CHECK(result && result->cosine > 0);
        for (float value : decoded) {
            CHECK(std::isfinite(value));
        }
    }

    x.fill(-1);
    if constexpr (Block::kind == iq::format::ternary) {
        for (unsigned i = 0; i < x.size(); ++i) {
            x[i] = i % 8 == 0 ? -1.0f : 0.0f;
        }
    }
    CHECK(iq::encode(x, block));
    CHECK(iq::decode(block, decoded));
    CHECK(x == decoded);
}

} // namespace test

int main() {
    test::verify_bounds<iq::block15>();
    test::verify_bounds<iq::block20>();
}
