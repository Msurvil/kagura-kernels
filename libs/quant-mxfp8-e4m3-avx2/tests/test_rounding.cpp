#include "test_support.hpp"

#include <cmath>

namespace {
void check_triplet(int lower, std::uint8_t scale) {
    const auto lo = static_cast<std::uint8_t>(lower);
    const auto hi = static_cast<std::uint8_t>(lower + 1);
    const double halfway = (mxfp8::scalar::decode_value_f64(lo, scale)
                          + mxfp8::scalar::decode_value_f64(hi, scale)) * 0.5;
    constexpr float limit = std::numeric_limits<float>::max();
    if (halfway >= limit) {
        return;
    }
    const float mid = static_cast<float>(halfway);
    CHECK(mid == halfway);
    const float below = std::nextafter(mid, 0.0f);
    const float above = std::nextafter(mid, limit);
    const auto tie = (lo & 1) ? hi : lo;
    const float values[]{below, mid, above};
    const std::uint8_t codes[]{lo, tie, hi};
    test::Values input;
    mxfp8::Block expected;
    expected.scale = scale;
    for (int i = 0; i < 32; ++i) {
        const bool negative = i % 2 != 0;
        input[i] = negative ? -values[i % 3] : values[i % 3];
        expected.codes[i] = static_cast<std::uint8_t>((negative ? 128 : 0) | codes[i % 3]);
        CHECK(mxfp8::scalar::encode_value(input[i], scale) == expected.codes[i]);
    }
    CHECK(mxfp8::scalar::encode_block(input, scale) == expected);
    CHECK(mxfp8::avx2::encode_block(input, scale) == expected);
}
} // namespace

int main() {
    for (int s = 0; s < 255; ++s) {
        for (int lo = 0; lo < 126; ++lo) {
            ::check_triplet(lo, static_cast<std::uint8_t>(s));
        }
    }
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float limit = std::numeric_limits<float>::max();
    const test::Values input{0.0f, -0.0f, 448, -448, 449, -449, 464, -464, limit, -limit,
                             inf, -inf, std::bit_cast<float>(0x7f800001u),
                             std::bit_cast<float>(0xffc00100u)};
    const mxfp8::Block expected{{0, 128, 126, 254, 126, 254, 126, 254, 126, 254,
                                 126, 254, 127, 255}, 127};
    CHECK(mxfp8::scalar::encode_block(input, 127) == expected);
    CHECK(mxfp8::avx2::encode_block(input, 127) == expected);
    const auto invalid = mxfp8::avx2::encode_block(input, 255);
    CHECK(invalid == mxfp8::scalar::encode_block(input, 255));
    CHECK(invalid.scale == 255);
    for (const auto c : invalid.codes) {
        CHECK(c == 127);
    }
}
