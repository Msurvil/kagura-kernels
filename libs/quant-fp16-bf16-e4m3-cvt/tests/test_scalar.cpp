#include "check.hpp"

using enum fp_cvt::format;
using fp_cvt::convert_one;

static_assert(convert_one<fp16, fp32>(1.0f) == 0x3c00);
static_assert(convert_one<bf16, fp32>(-0.0f) == 0x8000);
static_assert(convert_one<fp32, e4m3>(0x7e) == 448.0f);
static_assert(convert_one<fp32, e5m2>(0x7b) == 57344.0f);
static_assert(convert_one<fp16, e5m2>(0x01) == 0x0100);
static_assert(convert_one<bf16, fp16>(1) == 0x3380);
static_assert(convert_one<fp16, bf16>(0x3f80) == 0x3c00);
static_assert(convert_one<e4m3, fp32>(0x1p-10f) == 0);
static_assert(convert_one<e5m2, fp32>(0x1.8p-16f) == 2);

int main() {
    CHECK(convert_one<fp32, fp16>(0x03ff) == 0x1.ff8p-15f);
    CHECK(convert_one<fp32, fp16>(0x0400) == 0x1p-14f);
    CHECK(convert_one<fp32, fp16>(0x7bff) == 65504.0f);
    CHECK(convert_one<fp16, fp32>(65519.0f) == 0x7bff);
    CHECK(convert_one<fp16, fp32>(65520.0f) == 0x7c00);
    CHECK(convert_one<fp16, fp32>(-0x1p-25f) == 0x8000);
    CHECK(convert_one<bf16, fp32>(test::as_float(0x00008001)) == 1);
    CHECK(convert_one<bf16, fp32>(test::as_float(0x7f7f8000)) == 0x7f80);
    CHECK(convert_one<fp32, e4m3>(1) == 0x1p-9f);
    CHECK(convert_one<fp32, e4m3>(8) == 0x1p-6f);
    CHECK(convert_one<fp32, e4m3>(0x78) == 256.0f);
    CHECK(convert_one<e4m3, fp32>(-1.0e30f) == 0xfe);
    CHECK(convert_one<e4m3, e5m2>(0x7c) == 0x7e);
    CHECK(convert_one<e4m3, fp16>(0xfc00) == 0xfe);
    CHECK(convert_one<e5m2, fp32>(61440.0f) == 0x7c);
    CHECK(convert_one<e5m2, fp32>(-0x1p-17f) == 0x80);
    CHECK(convert_one<fp16, e5m2>(0xfc) == 0xfc00);

    // Keep high payload bits, quiet signaling inputs and retain the sign.
    const auto snan = test::as_float(0xff800001);
    CHECK(convert_one<fp16, fp32>(snan) == 0xfe00);
    CHECK(convert_one<bf16, fp32>(snan) == 0xffc0);
    CHECK(convert_one<e4m3, fp32>(snan) == 0xff);
    CHECK(convert_one<e5m2, fp32>(snan) == 0xfe);
    CHECK(convert_one<e5m2, fp32>(test::as_float(0x7fa00000)) == 0x7f);
    CHECK(convert_one<bf16, fp16>(0x7d55) == 0x7fea);
    CHECK(convert_one<fp16, bf16>(0xff81) == 0xfe08);
    CHECK(test::bits(convert_one<fp32, e4m3>(0xff)) == 0xfff00000);
    CHECK(test::bits(convert_one<fp32, e5m2>(0x7d)) == 0x7fe00000);

    // Rounding via half first would incorrectly produce an exact FP8 tie.
    CHECK(convert_one<e4m3, fp32>(test::as_float(0x3f880001)) == 0x39);
    CHECK(convert_one<e5m2, fp32>(test::as_float(0x3f900001)) == 0x3d);
    test::each_pair([]<fp_cvt::format From, fp_cvt::format To> {
        const auto zero = convert_one<From, fp32>(-0.0f);
        const auto result = convert_one<To, From>(zero);
        CHECK(test::bits(result) == (1u << (8 * sizeof(result) - 1)));
    });
}
