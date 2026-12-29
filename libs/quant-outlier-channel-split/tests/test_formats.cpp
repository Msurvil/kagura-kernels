#include "check.hpp"
#include "ocs/formats.hpp"

static_assert(ocs::from_fp16(0x3c00) == 1.f && ocs::to_fp16(65504.f) == 0x7bff);
static_assert(ocs::from_bf16(0xc000) == -2.f && ocs::to_bf16(1.f) == 0x3f80);
static_assert(ocs::to_fp16(-0.f) == 0x8000 && ocs::to_bf16(-0.f) == 0x8000);

int main() {
    CHECK(ocs::to_fp16(1.f + 0x1p-11f) == 0x3c00);
    CHECK(ocs::to_fp16(1.f + 3 * 0x1p-11f) == 0x3c02);
    CHECK(ocs::to_fp16(0x1p-25f) == 0);
    CHECK(ocs::to_fp16(3 * 0x1p-25f) == 2);
    CHECK(ocs::to_fp16(0x1p-14f - 0x1p-25f) == 0x400);
    CHECK(ocs::to_fp16(65520.f) == 0x7c00);
    CHECK(ocs::to_bf16(1.f + 0x1p-8f) == 0x3f80);
    CHECK(ocs::to_bf16(1.f + 3 * 0x1p-8f) == 0x3f82);
    CHECK(ocs::to_bf16(0x1p-134f) == 0);
    for (unsigned i = 0; i <= 0xffff; ++i) {
        const auto code = static_cast<std::uint16_t>(i);
        const auto f = ocs::from_fp16(code);
        const auto b = ocs::from_bf16(code);
        if ((i & 0x7fff) > 0x7c00) {
            CHECK(std::isnan(f) && (ocs::to_fp16(f) & 0x7fff) > 0x7c00);
        } else {
            CHECK(ocs::to_fp16(f) == code);
            const int exponent = (i >> 10) & 31;
            if (exponent < 31) {
                const float significand = static_cast<float>((i & 1023) + (exponent ? 1024 : 0));
                const auto value = std::ldexp(significand, exponent ? exponent - 25 : -24);
                CHECK(f == ((i & 0x8000) ? -value : value));
            }
        }
        if ((i & 0x7fff) > 0x7f80) {
            CHECK(std::isnan(b) && (ocs::to_bf16(b) & 0x7fff) > 0x7f80);
        } else {
            CHECK(ocs::to_bf16(b) == code);
            CHECK(std::bit_cast<std::uint32_t>(b) == (i << 16));
        }
    }
}
