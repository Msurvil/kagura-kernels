#include "test_support.hpp"

#include <algorithm>
#include <cmath>

namespace {
double expected(int code, int scale) {
    const int exp = (code >> 3) & 15;
    const int mantissa = code & 7;
    const int numerator = exp ? 8 + mantissa : mantissa;
    const double value = std::ldexp(static_cast<double>(numerator),
                                    std::max(1, exp) - 10 + scale - 127);
    return code < 128 ? value : -value;
}
} // namespace

int main() {
    for (int s = 0; s <= 255; ++s) {
        for (int first = 0; first < 256; first += 32) {
            mxfp8::Block block;
            block.scale = static_cast<std::uint8_t>(s);
            for (int j = 0; j < 32; ++j) {
                block.codes[j] = static_cast<std::uint8_t>(first + j);
            }
            test::Values ref, out;
            mxfp8::scalar::decode_block(block, ref);
            mxfp8::avx2::decode_block(block, out);
            test::compare(ref, out);
            const auto encoded = mxfp8::avx2::encode_block(out, block.scale);
            CHECK(encoded == mxfp8::scalar::encode_block(ref, block.scale));
            for (int j = 0; j < 32; ++j) {
                const auto c = block.codes[j];
                const auto f64 = mxfp8::scalar::decode_value_f64(c, block.scale);
                if (s == 255 || (c & 127) == 127) {
                    const bool negative = s != 255 && c == 255;
                    CHECK(std::isnan(f64));
                    CHECK(test::bits(out[j]) == (negative ? 0xffc00000u : 0x7fc00000u));
                    CHECK(encoded.codes[j] == (negative ? 255 : 127));
                } else {
                    const double exact = ::expected(c, s);
                    CHECK(std::bit_cast<std::uint64_t>(f64) == std::bit_cast<std::uint64_t>(exact));
                    constexpr double limit = std::numeric_limits<float>::max();
                    const float x = static_cast<float>(std::clamp(exact, -limit, limit));
                    CHECK(test::bits(out[j]) == test::bits(x));
                    if (std::abs(exact) <= limit) {
                        CHECK(encoded.codes[j] == c);
                    }
                }
            }
        }
    }
}
