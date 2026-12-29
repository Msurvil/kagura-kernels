#include "support.hpp"

using namespace qlora;

static_assert(static_cast<float>(BFloat16(1.25f)) == 1.25f);
static_assert(BFloat16(1.00390625f).bits == 0x3f80);
static_assert(BFloat16(1.01171875f).bits == 0x3f82);
static_assert(std::bit_cast<std::uint32_t>(e2m1(8)) == 0x80000000U);
static_assert(e8m0(0) == 0x1p-127f && e8m0(254) == 0x1p127f);

int main() {
    constexpr double table[]{0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};
    Block block;
    for (std::size_t i = 0; i < 16; ++i)
        block.data[i] = static_cast<std::uint8_t>((15 - i) * 16 + i);
    for (int e = 0; e < 256; ++e) {
        block.scale = static_cast<std::uint8_t>(e);
        std::array<double, 32> wide;
        std::array<float, 32> narrow;
        decode_block<double>(block, wide);
        decode_block<float>(block, narrow);
        for (std::size_t j = 0; j < 32; ++j) {
            if (e == 255) {
                CHECK(std::isnan(wide[j]) && std::isnan(narrow[j]));
                continue;
            }
            const double expected = std::ldexp(table[j % 2 ? 15 - j / 2 : j / 2], e - 127);
            CHECK(wide[j] == expected);
            CHECK(std::signbit(wide[j]) == std::signbit(expected));
            CHECK(std::signbit(narrow[j]) == std::signbit(expected));
            if (std::abs(expected) > std::numeric_limits<float>::max())
                CHECK(std::isinf(narrow[j]));
            else
                CHECK(narrow[j] == expected);
        }
    }
    // Every stored BF16 pattern round-trips, with signaling NaNs quieted.
    for (unsigned i = 0; i < 65536; ++i) {
        BFloat16 w;
        w.bits = static_cast<std::uint16_t>(i);
        const auto value = static_cast<float>(w);
        CHECK(BFloat16(value).bits == (std::isnan(value) ? i | 0x40U : i));
    }
    CHECK(std::isnan(static_cast<float>(BFloat16(std::bit_cast<float>(0x7f800001U)))));
}
