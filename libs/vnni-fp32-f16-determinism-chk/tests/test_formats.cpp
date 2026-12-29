#include "test.hpp"

using namespace parity;
static_assert(Fp16::from_float(1.f).bits == 0x3c00);
static_assert(Fp16{1}.to_float() == 0x1p-24f);
static_assert(Bf16::from_float(-0.f).bits == 0x8000);
static_assert(Bf16{0x3f80}.to_float() == 1.f);

int main() {
    for (unsigned i = 0; i <= 65535; ++i) {
        const auto bits = static_cast<std::uint16_t>(i);
        const auto h = Fp16{bits}.to_float();
        const unsigned exp = (i >> 10) & 31;
        const unsigned frac = i & 1023;
        if (exp != 31) {
            float expected = exp ? std::ldexp(static_cast<float>(1024 + frac), static_cast<int>(exp) - 25)
                                 : std::ldexp(static_cast<float>(frac), -24);
            if (i & 0x8000) expected = -expected;
            CHECK(test::same_bits(h, expected));
            CHECK(Fp16::from_float(h).bits == bits);
        } else if (frac == 0) {
            CHECK(std::isinf(h) && Fp16::from_float(h).bits == bits);
        } else {
            CHECK(std::isnan(h) && Fp16::from_float(h).bits == (bits | 0x200));
        }

        const auto b = Bf16{bits}.to_float();
        CHECK(std::bit_cast<std::uint32_t>(b) == (i << 16));
        const bool nan = (bits & 0x7fff) > 0x7f80;
        CHECK(Bf16::from_float(b).bits == (nan ? bits | 0x40 : bits));
    }
    CHECK(Fp16::from_float(0x1p-25f).bits == 0);
    CHECK(Fp16::from_float(std::nextafter(0x1p-25f, 1.f)).bits == 1);
    CHECK(Fp16::from_float(0x1.ffcp-15f).bits == 0x400);
    CHECK(Fp16::from_float(1 + 0x1p-11f).bits == 0x3c00);
    CHECK(Fp16::from_float(1 + 3 * 0x1p-11f).bits == 0x3c02);
    CHECK(Fp16::from_float(65519.f).bits == 0x7bff);
    CHECK(Fp16::from_float(-65520.f).bits == 0xfc00);
    CHECK(Bf16::from_float(1 + 0x1p-8f).bits == 0x3f80);
    CHECK(Bf16::from_float(1 + 3 * 0x1p-8f).bits == 0x3f82);
    CHECK(Bf16::from_float(std::bit_cast<float>(0x7f800001u)).bits == 0x7fc0);
}
