#include "ngram/decoder.hpp"
#include "test_support.hpp"

#include <array>
#include <cmath>
#include <stdexcept>

using namespace ngram;

static_assert(decode_value(0x38, 127) == 1.0f);
static_assert(decode_value(0xfe, 127) == -448.0f);
static_assert(std::bit_cast<std::uint32_t>(decode_value(0x80, 254)) == 0x80000000u);
static_assert(std::bit_cast<std::uint32_t>(decode_value(1, 0)) == 0x2000u);

std::uint32_t reference(int code, int scale) {
    if ((code & 127) == 127 || scale == 255) {
        return 0x7fc00000u;
    }
    const int exponent = (code >> 3) & 15;
    const double fraction = (code & 7) / 8.0;
    const double value = exponent == 0 ? fraction / 64.0
                                       : std::ldexp(1.0 + fraction, exponent - 7);
    const double product = std::ldexp(value, scale - 127);
    if (product > std::numeric_limits<float>::max()) {
        return code & 128 ? 0xff800000u : 0x7f800000u;
    }
    return std::bit_cast<std::uint32_t>(static_cast<float>((code & 128) ? -product : product));
}

int main() {
    std::array<Byte, 256> all_codes{};
    std::array<float, 256> values{};
    std::array<Byte, 8> groups{};
    for (int code = 0; code < 256; ++code) {
        all_codes[code] = static_cast<Byte>(code);
    }
    for (int scale = 0; scale < 256; ++scale) {
        groups.fill(static_cast<Byte>(scale));
        decode_row(all_codes, groups, values);
        for (int code = 0; code < 256; ++code) {
            const auto actual = decode_value(static_cast<Byte>(code), static_cast<Byte>(scale));
            check(std::bit_cast<std::uint32_t>(actual) == reference(code, scale));
            check(std::bit_cast<std::uint32_t>(values[code]) == reference(code, scale));
        }
    }

    std::array<Byte, 96> codes{};
    codes.fill(0xb8);
    const Byte scales[]{0, 127, 130};
    std::array<float, 96> output{};
    decode_row(codes, scales, output);
    check(output[0] == -0x1p-127f && output[31] == output[0]);
    check(output[32] == -1.0f && output[63] == output[32]);
    check(output[64] == -8.0f && output[95] == output[64]);

    expect_error<std::invalid_argument>([] { decode_row({}, {}, {}); });
    expect_error<std::invalid_argument>([&] {
        decode_row(std::span(codes).first(95), scales, output);
    });
    expect_error<std::invalid_argument>([&] {
        decode_row(codes, std::span(scales).first(2), output);
    });
    expect_error<std::invalid_argument>([&] {
        decode_row(codes, scales, std::span(output).first(95));
    });
}
