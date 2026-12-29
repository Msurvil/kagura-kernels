#include "check.hpp"

#include <cmath>
#include <limits>

namespace test {

float magnitude(unsigned code) {
    const int exponent = static_cast<int>(code / 8);
    if (exponent == 0) return std::ldexp(static_cast<float>(code), -9);
    return std::ldexp(1.0f + static_cast<float>(code % 8) / 8.0f, exponent - 7);
}

void check_fp8() {
    const float inf = std::numeric_limits<float>::infinity();
    for (unsigned code = 0; code < 256; ++code) {
        const auto raw = static_cast<ragged::fp8_e4m3>(code);
        const float x = ragged::from_fp8(raw);
        const auto mag = code & 127U;
        CHECK(std::signbit(x) == (code >= 128));
        if (mag == 127) {
            CHECK(std::isnan(x));
        } else {
            CHECK(std::fabs(x) == test::magnitude(mag));
        }
        CHECK(ragged::to_fp8(x) == raw);
    }
    for (unsigned i = 0; i < 126; ++i) {
        const float mid = (test::magnitude(i) + test::magnitude(i + 1)) / 2.0f;
        const auto even = i + (i & 1U);
        CHECK(ragged::to_fp8(mid) == even);
        CHECK(ragged::to_fp8(-mid) == (even | 128U));
        CHECK(ragged::to_fp8(std::nextafter(mid, 0.0f)) == i);
        CHECK(ragged::to_fp8(std::nextafter(mid, inf)) == i + 1);
    }
    CHECK(ragged::to_fp8(inf) == 0x7e);
    CHECK(ragged::to_fp8(-inf) == 0xfe);
    CHECK(ragged::to_fp8(449.0f) == 0x7e);
    CHECK(ragged::to_fp8(-0.0f) == 0x80);
    CHECK(ragged::to_fp8(std::numeric_limits<float>::denorm_min()) == 0);
}

void check_bf16() {
    for (std::uint32_t i = 0; i < 65536; ++i) {
        const float x = ragged::from_bf16(static_cast<ragged::bf16>(i));
        CHECK(test::bits(x) == (i << 16));
        const bool nan = (i & 0x7fffU) > 0x7f80U;
        CHECK(ragged::to_bf16(x) == (nan ? i | 0x40U : i));
        if (!nan && (i & 0x7fffU) != 0x7f80U) {
            const auto tie = (i << 16) | 0x8000U;
            CHECK(ragged::to_bf16(std::bit_cast<float>(tie - 1U)) == i);
            CHECK(ragged::to_bf16(std::bit_cast<float>(tie)) == i + (i & 1U));
            CHECK(ragged::to_bf16(std::bit_cast<float>(tie + 1U)) == i + 1);
        }
    }
    CHECK(ragged::to_bf16(std::bit_cast<float>(0x7f800001U)) == 0x7fc0);
    CHECK(ragged::to_bf16(std::bit_cast<float>(0xff800001U)) == 0xffc0);
}

} // namespace test

int main() {
    test::check_fp8();
    test::check_bf16();
}
